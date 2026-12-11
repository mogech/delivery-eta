from dataclasses import dataclass

from .features import FEATURES, REQUEST_FIELDS, WarehouseStore
from .io import read_json, sha256, write_json
from .model import Predictor

CONTRACT = {
    "request_schema": "eta-request-v1",
    "warehouse_schema": "warehouse-events-v1",
    "features": list(FEATURES),
    "request_fields": list(REQUEST_FIELDS),
    "cutoff_policy": "order and warehouse event/arrival at or before decision",
}


@dataclass(frozen=True)
class Bundle:
    manifest: dict
    predictor: Predictor
    store: WarehouseStore
    policy: dict

    @property
    def version(self):
        return self.manifest["version"]


def save_bundle(out, version, spec, config, provenance, source_version):
    directory = out / "artifacts" / version
    write_json(directory / "predictor.json", spec)
    write_json(directory / "transform.json", {"contract": CONTRACT, "policy": config["service"]})
    data = out / "data" / "warehouse.csv"
    manifest = {
        "version": version, "code_sha256": source_version,
        "model_kind": spec["kind"], "model_format": spec["format"],
        "data": {"file": "../../data/warehouse.csv", "sha256": sha256(data)},
        "files": {name: sha256(directory / name) for name in ("predictor.json", "transform.json")},
        "fit": provenance,
    }
    write_json(directory / "manifest.json", manifest)
    return directory


def load_bundle(directory):
    manifest = read_json(directory / "manifest.json")
    if set(manifest["files"]) != {"predictor.json", "transform.json"}:
        raise ValueError("Неполный комплект артефактов")
    for name, digest in manifest["files"].items():
        if sha256(directory / name) != digest:
            raise ValueError(f"Контрольная сумма артефакта: {name}")
    transform = read_json(directory / "transform.json")
    if transform["contract"] != CONTRACT:
        raise ValueError("Несовместимый контракт преобразований")
    data = directory / manifest["data"]["file"]
    if sha256(data) != manifest["data"]["sha256"]:
        raise ValueError("Контрольная сумма снимка признаков")
    spec = read_json(directory / "predictor.json")
    if (spec["kind"], spec["format"]) != (manifest["model_kind"], manifest["model_format"]):
        raise ValueError("Несовместимый формат модели")
    return Bundle(manifest, Predictor(spec), WarehouseStore.from_csv(data), transform["policy"])
