#!/usr/bin/env python3
# ---------------------------------------------------------------------
# Face detection (MTCNN) + embedding (FaceNet) + FAISS vector database
# + Age estimation (age_googlenet.onnx)
# ---------------------------------------------------------------------

import os
import cv2
import numpy as np
import pickle
import faiss
import torch
import onnxruntime
from facenet_pytorch import MTCNN, InceptionResnetV1
from loguru import logger


class FaceManager:
    """Detect faces, compute embeddings, and manage a FAISS vector DB."""

    EMBED_DIM = 512
    DB_DIR = "face_db"
    DEBUG_DIR = "debug"
    AGE_CLASSES = ['(0-2)', '(4-6)', '(8-12)', '(15-20)',
                   '(25-32)', '(38-43)', '(48-53)', '(60-100)']

    def __init__(self, similarity_threshold=0.55, device=None,
                 age_model_path="model/age_googlenet.onnx"):
        self.similarity_threshold = similarity_threshold

        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        logger.info(f"FaceManager using device: {self.device}")

        # Face detector — returns cropped & aligned 160x160 face tensors
        self.mtcnn = MTCNN(
            image_size=160,
            margin=20,
            min_face_size=40,
            thresholds=[0.6, 0.7, 0.7],
            keep_all=False,          # best face only per crop
            post_process=True,       # normalize to [-1, 1]
            device=self.device,
        )

        # Face embedding model
        self.facenet = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)

        # Age estimation model
        self.age_session = None
        if os.path.exists(age_model_path):
            self.age_session = onnxruntime.InferenceSession(age_model_path)
            logger.info(f"Age model loaded: {age_model_path}")
        else:
            logger.warning(f"Age model not found: {age_model_path}")

        # FAISS index (inner-product on L2-normalized vectors = cosine sim)
        self.index = faiss.IndexFlatIP(self.EMBED_DIM)
        self.person_ids: list[int] = []       # maps index row → person_id
        self.next_person_id = 1

        # Track → person_id cache (so we don't re-identify every frame)
        self.track_to_person: dict[int, int] = {}
        # Track → age cache
        self.track_to_age: dict[int, str] = {}
        # Track → number of frames since last face check
        self.track_check_counter: dict[int, int] = {}
        self.CHECK_INTERVAL = 15  # re-check face every N frames

        # Create dirs
        os.makedirs(self.DB_DIR, exist_ok=True)
        os.makedirs(self.DEBUG_DIR, exist_ok=True)

        self._load_db()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect_and_identify(self, frame, tlwh, track_id, frame_id):
        """
        Given a person bounding box (tlwh) in the frame:
        1. Crop the person region
        2. Detect face
        3. Embed & search in vector DB
        4. Estimate age
        5. Return (person_id, is_identified, age_label)

        Returns:
            person_id (int or None)  — assigned person ID or None
            is_identified (bool)     — True if matched in DB
            age_label (str or None)  — estimated age range
        """
        # If this track already has a person_id, skip unless re-check needed
        if track_id in self.track_to_person:
            self.track_check_counter[track_id] = self.track_check_counter.get(track_id, 0) + 1
            if self.track_check_counter[track_id] < self.CHECK_INTERVAL:
                return self.track_to_person[track_id], True, self.track_to_age.get(track_id)
            self.track_check_counter[track_id] = 0

        # Crop person region from frame
        x1, y1, w, h = [int(v) for v in tlwh]
        x2, y2 = x1 + w, y1 + h
        fh, fw = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(fw, x2), min(fh, y2)

        if x2 - x1 < 30 or y2 - y1 < 30:
            return (self.track_to_person.get(track_id),
                    track_id in self.track_to_person,
                    self.track_to_age.get(track_id))

        person_crop = frame[y1:y2, x1:x2]

        # Detect face inside the person crop (MTCNN expects RGB)
        rgb_crop = cv2.cvtColor(person_crop, cv2.COLOR_BGR2RGB)
        face_tensor = self.mtcnn(rgb_crop)  # (3, 160, 160) or None

        if face_tensor is None:
            return (self.track_to_person.get(track_id),
                    track_id in self.track_to_person,
                    self.track_to_age.get(track_id))

        # Save debug crop
        self._save_debug(person_crop, face_tensor, track_id, frame_id)

        # Compute embedding
        embedding = self._embed(face_tensor)

        # Estimate age
        age_label = self._estimate_age(face_tensor)
        self.track_to_age[track_id] = age_label

        # Search vector DB
        person_id, sim = self._search(embedding)

        if person_id is not None:
            # Known person
            self.track_to_person[track_id] = person_id
            return person_id, True, age_label
        else:
            # New person — add to DB
            new_id = self._add(embedding)
            self.track_to_person[track_id] = new_id
            logger.info(f"New person registered: ID={new_id} (track {track_id}), age={age_label}")
            return new_id, True, age_label

    def cleanup_tracks(self, active_track_ids: set):
        """Remove stale tracks from cache."""
        stale = [tid for tid in self.track_to_person if tid not in active_track_ids]
        for tid in stale:
            del self.track_to_person[tid]
            self.track_check_counter.pop(tid, None)
            self.track_to_age.pop(tid, None)

    def save_db(self):
        """Persist FAISS index + ID mapping to disk."""
        if self.index.ntotal == 0:
            logger.info("Vector DB is empty, nothing to save.")
            return
        faiss.write_index(self.index, os.path.join(self.DB_DIR, "faces.index"))
        with open(os.path.join(self.DB_DIR, "meta.pkl"), "wb") as f:
            pickle.dump({
                "person_ids": self.person_ids,
                "next_person_id": self.next_person_id,
            }, f)
        logger.info(f"Saved vector DB: {self.index.ntotal} faces, "
                     f"{self.next_person_id - 1} persons")

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _load_db(self):
        index_path = os.path.join(self.DB_DIR, "faces.index")
        meta_path = os.path.join(self.DB_DIR, "meta.pkl")
        if os.path.exists(index_path) and os.path.exists(meta_path):
            self.index = faiss.read_index(index_path)
            with open(meta_path, "rb") as f:
                meta = pickle.load(f)
            self.person_ids = meta["person_ids"]
            self.next_person_id = meta["next_person_id"]
            logger.info(f"Loaded vector DB: {self.index.ntotal} faces, "
                         f"{self.next_person_id - 1} persons")

    def _embed(self, face_tensor):
        """Compute L2-normalized 512-d embedding."""
        with torch.no_grad():
            face_batch = face_tensor.unsqueeze(0).to(self.device)
            emb = self.facenet(face_batch).cpu().numpy().flatten()
        # L2 normalize for cosine similarity via inner product
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb /= norm
        return emb.astype(np.float32)

    def _search(self, embedding):
        """Search FAISS index. Returns (person_id, similarity) or (None, 0)."""
        if self.index.ntotal == 0:
            return None, 0.0
        emb = embedding.reshape(1, -1)
        scores, indices = self.index.search(emb, 1)
        sim = scores[0][0]
        idx = indices[0][0]
        if sim >= self.similarity_threshold and idx >= 0:
            return self.person_ids[idx], float(sim)
        return None, 0.0

    def _add(self, embedding):
        """Add embedding to FAISS index and assign new person ID."""
        pid = self.next_person_id
        self.next_person_id += 1
        self.index.add(embedding.reshape(1, -1))
        self.person_ids.append(pid)
        return pid

    def _estimate_age(self, face_tensor):
        """Estimate age range from a face tensor using age_googlenet."""
        if self.age_session is None:
            return None
        try:
            # Convert face tensor to BGR image for age model
            face_img = face_tensor.permute(1, 2, 0).cpu().numpy()
            face_img = ((face_img * 128) + 127.5).clip(0, 255).astype(np.uint8)
            face_img = cv2.cvtColor(face_img, cv2.COLOR_RGB2BGR)

            # age_googlenet expects 224x224, mean-subtracted blob
            blob = cv2.dnn.blobFromImage(
                face_img, 1.0, (224, 224),
                (78.4263377603, 87.7689143744, 114.895847746),
                swapRB=False,
            )
            input_name = self.age_session.get_inputs()[0].name
            output = self.age_session.run(None, {input_name: blob})
            age_idx = int(np.argmax(output[0]))
            return self.AGE_CLASSES[age_idx]
        except Exception as e:
            logger.warning(f"Age estimation failed: {e}")
            return None

    def _save_debug(self, person_crop, face_tensor, track_id, frame_id):
        """Save cropped face to debug folder."""
        try:
            # Convert face tensor back to image for saving
            face_img = face_tensor.permute(1, 2, 0).cpu().numpy()
            face_img = ((face_img * 128) + 127.5).clip(0, 255).astype(np.uint8)
            face_img = cv2.cvtColor(face_img, cv2.COLOR_RGB2BGR)

            fname = f"track{track_id}_frame{frame_id}.jpg"
            cv2.imwrite(os.path.join(self.DEBUG_DIR, fname), face_img)
        except Exception as e:
            logger.warning(f"Failed to save debug crop: {e}")
