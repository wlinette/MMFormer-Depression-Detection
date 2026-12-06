"""Store independently recoverable checkpoint versions in a private Kaggle Dataset."""
import hashlib
import json
import os
import re
import tempfile
import time
from pathlib import Path

from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
from requests.exceptions import HTTPError

SNAPSHOT = "snapshot.json"
REQUIRED = {"last.pt", "best_model.pt", "history.csv"}
OPTIONAL = {"metrics.json"}


def file_record(path):
    with path.open("rb") as stream:
        return {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


class KaggleBackup:
    def __init__(self, ref):
        import kaggle

        if not re.fullmatch(r"[a-z0-9-]+/[a-z0-9-]{6,50}", ref):
            raise ValueError("Usa el identificador de respaldo propietario/dataset de Kaggle.")
        self.api = kaggle.api
        self.owner, self.slug = ref.split("/")
        self.ref = ref
        if self.api.get_config_value(self.api.CONFIG_NAME_USER) != self.owner:
            raise ValueError("El token de respaldo debe pertenecer al propietario del dataset.")
        self.url = f"https://www.kaggle.com/datasets/{ref}"

    def dataset(self):
        request = ApiGetDatasetRequest()
        request.owner_slug = self.owner
        request.dataset_slug = self.slug
        try:
            with self.api.build_kaggle_client() as client:
                data = client.datasets.dataset_api_client.get_dataset(request)
        except HTTPError as error:
            if error.response is not None and error.response.status_code == 404:
                return None
            if error.response is not None and error.response.status_code == 403:
                # Kaggle also returns 403 for an unclaimed private slug.
                owned = self.api.dataset_list(mine=True, search=self.slug)
                if all(dataset.ref != self.ref for dataset in owned):
                    return None
            raise
        if not data.is_private:
            raise RuntimeError(f"El destino de respaldo debe ser privado: {self.url}")
        return data

    def receipt(self, version, directory):
        versioned = f"{self.ref}/{version}"
        self.api.dataset_download_file(versioned, SNAPSHOT, path=str(directory), force=True, unzip=True)
        snapshot = json.loads((directory / SNAPSHOT).read_text())
        files = set(snapshot["files"])
        valid_files = not files if snapshot["epoch"] == 0 else REQUIRED <= files <= REQUIRED | OPTIONAL
        if snapshot["backup_ref"] != self.ref or not valid_files:
            raise ValueError(f"Copia de seguridad inesperada en {versioned}.")
        return snapshot

    def files_match(self, version, snapshot):
        listing = self.api.dataset_list_files(f"{self.ref}/{version}")
        sizes = {item.name: item.total_bytes for item in listing.files}
        return all(sizes.get(name) == item["bytes"] for name, item in snapshot["files"].items())

    def restore(self, output):
        dataset = self.dataset()
        if dataset is None:
            return None
        version = dataset.current_version_number
        if not version:
            raise RuntimeError("Kaggle todavía procesa la primera copia. Espera a que esté disponible.")
        if (output / "last.pt").exists():
            raise FileExistsError("La recuperación remota necesita un directorio sin checkpoints.")
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
            stage = Path(temporary)
            snapshot = self.receipt(version, stage)
            if snapshot["epoch"] == 0:
                return None
            for name, expected in snapshot["files"].items():
                self.api.dataset_download_file(
                    f"{self.ref}/{version}", name, path=str(stage), force=True, unzip=True,
                )
                if file_record(stage / name) != expected:
                    raise ValueError(f"La copia descargada no coincide con SHA-256: {name}")
            output.mkdir(exist_ok=True)
            for name in [*sorted(set(snapshot["files"]) - {"last.pt"}), "last.pt"]:
                (stage / name).replace(output / name)
        print(f"Restaurada la época {snapshot['epoch']} desde {self.url}/versions/{version}", flush=True)
        return snapshot

    def initialize(self, workdir):
        """Create and verify the private destination before the first GPU epoch."""
        if self.dataset() is None:
            self.publish(workdir, {}, 0)

    def publish(self, output, config, epoch):
        paths = {}
        if epoch:
            paths = {name: output / name for name in REQUIRED}
            paths.update({name: output / name for name in OPTIONAL if (output / name).is_file()})
        snapshot = {
            "backup_ref": self.ref, "epoch": epoch, "config": config,
            "files": {name: file_record(path) for name, path in sorted(paths.items())},
        }
        dataset = self.dataset()
        version = dataset.current_version_number if dataset is not None else 0
        with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
            stage = Path(temporary)
            if dataset is not None:
                if not version:
                    raise RuntimeError("La primera copia todavía está en proceso.")
                previous = self.receipt(version, stage)
                if previous == snapshot:
                    if not self.files_match(version, previous):
                        raise RuntimeError("Kaggle todavía no confirma todos los archivos del respaldo.")
                    print(f"Copia ya verificada: {self.url}/versions/{version}", flush=True)
                    return
                if previous["epoch"] > epoch or (
                    previous["epoch"] == epoch and (
                        "metrics.json" in previous["files"] or epoch == 0 or any(
                            previous["files"][name] != snapshot["files"][name] for name in REQUIRED
                        )
                    )
                ):
                    raise RuntimeError("El respaldo contiene una versión distinta o más reciente. Restáurala primero.")
            for name, path in paths.items():
                os.link(path, stage / name)
            (stage / SNAPSHOT).write_text(json.dumps(snapshot, indent=2) + "\n")
            (stage / "dataset-metadata.json").write_text(json.dumps({
                "id": self.ref, "title": f"MMFformer LMVD {self.slug}"[:50],
                "licenses": [{"name": "other"}],
                "description": "Respaldo privado de la corrida MMFformer con LMVD.",
            }))
            if dataset is None:
                response = self.api.dataset_create_new(str(stage), public=False, quiet=True, convert_to_csv=False)
            else:
                response = self.api.dataset_create_version(
                    str(stage), f"Época {epoch}" + (" y evaluación final" if "metrics.json" in paths else ""),
                    quiet=True, convert_to_csv=False, delete_old_versions=False,
                )
            if response.error or str(response.status).lower() == "error":
                raise RuntimeError(f"Kaggle no aceptó el respaldo: {response.error}")
            (stage / SNAPSHOT).unlink()
            for _ in range(60):
                time.sleep(5)
                remote = self.dataset()
                if remote is None or remote.current_version_number <= version:
                    continue
                current = remote.current_version_number
                try:
                    if self.receipt(current, stage) == snapshot and self.files_match(current, snapshot):
                        print(f"Respaldo privado verificado: {self.url}/versions/{current}", flush=True)
                        return
                except HTTPError as error:
                    if error.response is None or error.response.status_code not in (404, 409, 429, 503):
                        raise
            raise TimeoutError(f"Kaggle recibió la copia, pero aún no pude verificarla: {self.url}")
