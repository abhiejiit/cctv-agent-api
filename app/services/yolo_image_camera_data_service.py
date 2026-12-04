"""On-demand YOLO analysis of a random sample image for a camera area."""

from __future__ import annotations

import json
import logging
import random
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from app.config import ObjectDetectionConfig, PROJECT_ROOT
from app.services.camera_data_service import CameraDataService, CameraSnapshot, Detection, ParkingSummary


logger = logging.getLogger(__name__)


class YOLOImageCameraDataService(CameraDataService):
    """Pick an area-specific image, run YOLO, persist, then return its full result."""

    def __init__(self, config: ObjectDetectionConfig) -> None:
        self._config = config
        self._images_root = self._resolve(config.images_directory)
        self._observations_root = self._resolve(config.observations_directory)
        self._model_path = self._resolve(config.model_path)
        self._model = None
        self._model_lock = threading.Lock()
        self._inference_lock = threading.Lock()

    @staticmethod
    def _resolve(path: str) -> Path:
        value = Path(path).expanduser()
        return value if value.is_absolute() else PROJECT_ROOT / value

    def _load_model(self):
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    if not self._model_path.is_file():
                        raise FileNotFoundError(f"YOLO model file not found: {self._model_path}")
                    try:
                        from ultralytics import YOLO
                    except ImportError as exc:
                        raise RuntimeError(
                            "YOLO image detection is enabled, but optional vision dependencies are missing. "
                            "Install requirements-vision.txt."
                        ) from exc
                    self._model = YOLO(str(self._model_path))
                    logger.info("YOLO model loaded model=%s", self._model_path.name)
        return self._model

    def fetch_entity(
        self,
        *,
        camera_id: str,
        entity_requested: str,
        property_requested: str | None,
        user_question: str,
    ) -> CameraSnapshot:
        del user_question
        folder_name = self._config.camera_folders.get(camera_id)
        if not folder_name:
            raise ValueError(f"No sample image folder configured for camera {camera_id}")
        image_directory = (self._images_root / folder_name).resolve()
        if self._images_root.resolve() not in image_directory.parents:
            raise ValueError("Configured camera image folder must remain under images_directory")
        allowed_extensions = {extension.casefold() for extension in self._config.image_extensions}
        images = [
            path for path in image_directory.iterdir()
            if path.is_file() and path.suffix.casefold() in allowed_extensions
        ] if image_directory.is_dir() else []
        if not images:
            raise FileNotFoundError(f"No sample images found for camera {camera_id}")

        image_path = random.choice(images)
        model = self._load_model()
        with self._inference_lock:
            results = model.predict(
                source=str(image_path),
                conf=self._config.confidence_threshold,
                verbose=False,
            )
        if not results:
            raise RuntimeError("YOLO returned no result for the selected image")

        result = results[0]
        boxes = result.boxes
        names = result.names
        detections: list[Detection] = []
        if boxes is not None:
            for box in boxes:
                class_index = int(box.cls.item())
                class_name = str(names[class_index])
                confidence = float(box.conf.item())
                coordinates = [int(round(value)) for value in box.xyxy[0].tolist()]
                detections.append(
                    Detection(
                        class_name=class_name,
                        confidence=confidence,
                        bbox=coordinates,
                    )
                )

        captured_at = datetime.now(timezone.utc)
        snapshot = CameraSnapshot(
            source="sample_image_yolo",
            data_status="mock",
            camera_id=camera_id,
            captured_at=captured_at,
            requested_entity=entity_requested,
            requested_property=property_requested,
            detected=any(d.class_name.casefold() == entity_requested.casefold() for d in detections),
            count=len(detections),
            detections=detections,
            image_name=image_path.name,
            model_name=self._model_path.name,
        )
        snapshot = self._persist(snapshot)
        logger.info(
            "YOLO image analysis completed camera_id=%s image=%s detections=%d",
            camera_id,
            image_path.name,
            len(detections),
        )
        return snapshot

    def _persist(self, snapshot: CameraSnapshot) -> CameraSnapshot:
        camera_directory = self._observations_root / snapshot.camera_id
        camera_directory.mkdir(parents=True, exist_ok=True)
        output_path = camera_directory / f"{uuid.uuid4().hex}.json"
        temporary_path = output_path.with_suffix(".json.tmp")
        temporary_path.write_text(
            json.dumps(snapshot.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary_path.replace(output_path)
        return CameraSnapshot.model_validate_json(output_path.read_text(encoding="utf-8"))

    def fetch_parking_summary(
        self,
        *,
        camera_id: str,
        metric_requested: str,
        user_question: str,
    ) -> ParkingSummary:
        del user_question
        if metric_requested != "vehicle_count":
            raise ValueError(
                "Parking-space occupancy cannot be inferred from object detection alone"
            )
        snapshot = self.fetch_entity(
            camera_id=camera_id,
            entity_requested="vehicle",
            property_requested=None,
            user_question="",
        )
        vehicle_classes = {"car", "truck", "bus", "motorcycle"}
        count = sum(d.class_name.casefold() in vehicle_classes for d in snapshot.detections)
        return ParkingSummary(
            source=snapshot.source,
            data_status=snapshot.data_status,
            camera_id=camera_id,
            captured_at=snapshot.captured_at,
            total_spaces=0,
            occupied_spaces=count,
            available_spaces=0,
            vehicles_detected=count,
            metric_requested=metric_requested,
        )
