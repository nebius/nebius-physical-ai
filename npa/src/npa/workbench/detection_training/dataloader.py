"""LanceDB-backed PyTorch dataset for BDD100K-shaped detection rows."""

from __future__ import annotations

import base64
import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from itertools import islice
from typing import Any, Iterable

REQUIRED_COLUMNS = ("image_bytes", "ann_bboxes", "ann_categories")
# Hides object-store latency behind the training step. Each waiting batch holds
# decoded images, so a larger value costs memory.
PREFETCH_BATCHES = 4
LOGGER = logging.getLogger(__name__)


class DetectionDatasetError(RuntimeError):
    """Raised when Lance rows cannot be converted into detector samples."""


class LanceViewRows:
    """Rows of one LanceDB view version, read on demand instead of up front."""

    def __init__(self, permutation: Any, view: str) -> None:
        self._permutation = permutation
        self._view = view

    def __len__(self) -> int:
        return len(self._permutation)

    def __getitem__(self, index: int) -> dict[str, Any]:
        # range() gives list semantics: negative indexes, IndexError at the end.
        return self.fetch([range(len(self))[index]])[0]

    def fetch(self, indices: list[int]) -> list[dict[str, Any]]:
        """Read several rows with one request.

        Args:
            indices: Zero-based row positions within the view.

        Returns:
            One dictionary per index, in the requested order.

        Raises:
            DetectionDatasetError: If LanceDB cannot read the rows.
        """
        try:
            return self._permutation.__getitems__(indices)
        except Exception as exc:
            raise DetectionDatasetError(
                f"failed to read Lance view {self._view}: {exc}"
            ) from exc


class LanceDetectionDataset:
    """PyTorch-style dataset backed by a LanceDB table or materialized view.

    Only row ids are held in memory. Images and annotations are read per batch,
    from the view version that was current when the dataset was created.
    """

    def __init__(
        self,
        *,
        lance_uri: str = "",
        view: str = "",
        filter_sql: str | None = None,
        rows: Iterable[dict[str, Any]] | None = None,
        limit: int | None = None,
        label_map: dict[str, int] | None = None,
        category_id_map: dict[int, int] | None = None,
    ) -> None:
        self.lance_uri = lance_uri
        self.view = view
        self.filter_sql = filter_sql
        self.label_map = label_map
        self.category_id_map = category_id_map
        if rows is None:
            self.rows = _open_lance_rows(lance_uri, view, filter_sql, limit)
            return
        self.rows = list(rows)
        if not self.rows:
            raise DetectionDatasetError("detection dataset is empty")
        _validate_columns(self.rows[0])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        return self._to_sample(self.rows[index])

    def __getitems__(self, indices: list[int]):
        """Load one batch; PyTorch calls this instead of ``__getitem__`` per row."""
        if isinstance(self.rows, LanceViewRows):
            batch_rows = self.rows.fetch(indices)
        else:
            batch_rows = [self.rows[index] for index in indices]
        return [self._to_sample(row) for row in batch_rows]

    def _to_sample(self, row: dict[str, Any]):
        return _row_to_sample(
            row,
            label_map=self.label_map,
            category_id_map=self.category_id_map,
        )


def collate_detection_batch(batch: list[tuple[Any, dict[str, Any]]]):
    """Collate detection samples as torchvision expects: lists of images and targets."""
    images, targets = zip(*batch)
    return list(images), list(targets)


def make_dataloader(
    *,
    lance_uri: str,
    view: str,
    batch_size: int,
    shuffle: bool = True,
    filter_sql: str | None = None,
    limit: int | None = None,
    label_map: dict[str, int] | None = None,
    category_id_map: dict[int, int] | None = None,
):
    """Create a torch DataLoader over a Lance materialized view."""
    dataloader_class = _prefetching_dataloader_class()
    dataset = LanceDetectionDataset(
        lance_uri=lance_uri,
        view=view,
        filter_sql=filter_sql,
        limit=limit,
        label_map=label_map,
        category_id_map=category_id_map,
    )
    return dataloader_class(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_detection_batch,
    )


def _prefetching_dataloader_class():
    """Build the DataLoader subclass lazily, because torch is an optional import."""
    try:
        from torch.utils.data import DataLoader
    except ImportError as exc:  # pragma: no cover - container/runtime path.
        raise DetectionDatasetError(
            "torch is required for DataLoader construction"
        ) from exc

    class PrefetchingDataLoader(DataLoader):
        """DataLoader that loads the next few batches in background threads.

        Threads, unlike worker processes, need no shared memory in the pod.
        """

        def __iter__(self):
            batches = iter(self.batch_sampler)
            executor = ThreadPoolExecutor(max_workers=PREFETCH_BATCHES)
            try:
                pending = deque(
                    executor.submit(self._load_batch, indices)
                    for indices in islice(batches, PREFETCH_BATCHES)
                )
                while pending:
                    batch = pending.popleft().result()
                    for indices in islice(batches, 1):
                        pending.append(executor.submit(self._load_batch, indices))
                    yield batch
            finally:
                executor.shutdown(cancel_futures=True)

        def _load_batch(self, indices: list[int]):
            return self.collate_fn(self.dataset.__getitems__(indices))

    return PrefetchingDataLoader


def _open_lance_rows(
    lance_uri: str,
    view: str,
    filter_sql: str | None,
    limit: int | None,
) -> LanceViewRows:
    if not lance_uri.strip() or not view.strip():
        raise DetectionDatasetError("lance_uri and view are required")
    try:
        import lancedb
        from lancedb.permutation import Permutation, permutation_builder
    except ImportError as exc:
        raise DetectionDatasetError(
            "lancedb is required to read detection views"
        ) from exc
    try:
        table = lancedb.connect(lance_uri).open_table(view)
        # A refresh during training must not change the rows behind an index.
        table.checkout(table.version)
        row_count = table.count_rows(filter_sql or None)
        if row_count == 0:
            raise DetectionDatasetError("detection dataset is empty")
        _validate_columns(table.schema.names)
        # Permutation.identity() returns a batch in table order on lancedb 0.30,
        # so build a row-id table, which keeps the sampler's order.
        builder = permutation_builder(table)
        if filter_sql:
            builder = builder.filter(filter_sql)
        permutation = Permutation.from_tables(table, builder.execute())
        if limit:
            permutation = permutation.with_take(min(limit, row_count))
        permutation = permutation.select_columns(list(REQUIRED_COLUMNS))
    except DetectionDatasetError:
        raise
    except Exception as exc:
        raise DetectionDatasetError(f"failed to read Lance view {view}: {exc}") from exc
    return LanceViewRows(permutation, view)


def _validate_columns(column_names: Iterable[str]) -> None:
    available = set(column_names)
    missing = [name for name in REQUIRED_COLUMNS if name not in available]
    if missing:
        raise DetectionDatasetError(
            f"detection view is missing required column(s): {', '.join(missing)}"
        )


def _row_to_sample(
    row: dict[str, Any],
    *,
    label_map: dict[str, int] | None = None,
    category_id_map: dict[int, int] | None = None,
):
    try:
        import numpy as np
        import torch
        from PIL import Image
    except ImportError as exc:
        raise DetectionDatasetError(
            "torch, numpy, and pillow are required to decode detection rows"
        ) from exc

    image = Image.open(BytesIO(_coerce_image_bytes(row["image_bytes"]))).convert("RGB")
    image_array = np.asarray(image, dtype="float32")
    image_tensor = (
        torch.as_tensor(image_array, dtype=torch.float32).permute(2, 0, 1) / 255.0
    )
    if label_map is None:
        raw_boxes = row["ann_bboxes"]
        raw_categories = row["ann_categories"]
        if len(raw_boxes) != len(raw_categories):
            raise DetectionDatasetError("ann_bboxes and ann_categories length mismatch")
        pairs = [
            (box, category)
            for raw_box, category in zip(
                raw_boxes, _coerce_categories(raw_categories), strict=True
            )
            if (box := _coerce_box_or_none(raw_box)) is not None
        ]
        boxes = [box for box, _ in pairs]
        categories = [category for _, category in pairs]
    else:
        boxes, categories = _coerce_mapped_targets(
            row["ann_bboxes"],
            row["ann_categories"],
            label_map=label_map,
            category_id_map=category_id_map,
        )
    target = {
        "boxes": torch.as_tensor(boxes, dtype=torch.float32)
        if boxes
        else torch.empty((0, 4), dtype=torch.float32),
        "labels": torch.as_tensor(categories, dtype=torch.int64)
        if categories
        else torch.empty((0,), dtype=torch.int64),
    }
    return image_tensor, target


def _coerce_image_bytes(value: Any) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, bytearray):
        return bytes(value)
    if isinstance(value, memoryview):
        return value.tobytes()
    if isinstance(value, str):
        try:
            return base64.b64decode(value, validate=True)
        except Exception:
            return value.encode("utf-8")
    if hasattr(value, "as_py"):
        return _coerce_image_bytes(value.as_py())
    raise DetectionDatasetError(f"unsupported image_bytes type: {type(value).__name__}")


def _coerce_boxes(value: Any) -> list[list[float]]:
    raw = value.as_py() if hasattr(value, "as_py") else value
    boxes: list[list[float]] = []
    for box in raw or []:
        coords = box.as_py() if hasattr(box, "as_py") else box
        if len(coords) != 4:
            raise DetectionDatasetError("each bbox must have four coordinates")
        x1, y1, x2, y2 = [float(coord) for coord in coords]
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])
    return boxes


def _coerce_categories(value: Any) -> list[int]:
    raw = value.as_py() if hasattr(value, "as_py") else value
    return [int(item.as_py() if hasattr(item, "as_py") else item) for item in raw or []]


def _coerce_mapped_targets(
    boxes_value: Any,
    categories_value: Any,
    *,
    label_map: dict[str, int],
    category_id_map: dict[int, int] | None = None,
) -> tuple[list[list[float]], list[int]]:
    raw_boxes = boxes_value.as_py() if hasattr(boxes_value, "as_py") else boxes_value
    raw_categories = (
        categories_value.as_py()
        if hasattr(categories_value, "as_py")
        else categories_value
    )
    boxes: list[list[float]] = []
    categories: list[int] = []
    unknown_labels: set[str] = set()
    unknown_count = 0
    if len(raw_categories or []) != len(raw_boxes or []):
        raise DetectionDatasetError("ann_bboxes and ann_categories length mismatch")
    for raw_category, raw_box in zip(
        raw_categories or [], raw_boxes or [], strict=True
    ):
        label_id = _mapped_label_id(raw_category, label_map, category_id_map)
        if label_id < 0:
            unknown_labels.add(
                str(
                    raw_category.as_py()
                    if hasattr(raw_category, "as_py")
                    else raw_category
                )
            )
            unknown_count += 1
            continue
        box = _coerce_box_or_none(raw_box)
        if box is None:
            continue
        boxes.append(box)
        categories.append(label_id)
    if unknown_labels:
        LOGGER.warning(
            "filtered %s detection annotation(s) with unknown label(s): %s",
            unknown_count,
            ", ".join(sorted(unknown_labels)),
        )
    return boxes, categories


def _mapped_label_id(
    value: Any, label_map: dict[str, int], category_id_map: dict[int, int] | None = None
) -> int:
    raw = value.as_py() if hasattr(value, "as_py") else value
    if isinstance(raw, str):
        return int(label_map.get(raw, -1))
    return (
        category_id_map.get(int(raw), -1) if category_id_map is not None else int(raw)
    )


def _coerce_box_or_none(value: Any) -> list[float] | None:
    coords = value.as_py() if hasattr(value, "as_py") else value
    if len(coords) != 4:
        raise DetectionDatasetError("each bbox must have four coordinates")
    x1, y1, x2, y2 = [float(coord) for coord in coords]
    if x2 > x1 and y2 > y1:
        return [x1, y1, x2, y2]
    return None
