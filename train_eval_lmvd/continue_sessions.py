"""Continue a private Kaggle run from one committed notebook output to the next."""
import argparse
import csv
import tempfile
import time
from pathlib import Path

import kaggle
from kagglesdk.kernels.types.kernels_api_service import ApiGetKernelRequest
from requests.exceptions import RequestException

from .make_notebook import build

REQUIRED_OUTPUTS = {"best_model.pt", "history.csv", "last.pt"}


def version_status(notebook, version):
    return kaggle.api.kernels_status(f"{notebook}/{version}")


def wait_for_output(notebook, version):
    failures = 0
    while True:
        try:
            job = version_status(notebook, version)
        except RequestException:
            failures += 1
            if failures == 3:
                raise
            time.sleep(30)
            continue
        failures = 0
        status = job.status.name
        if status == "COMPLETE":
            return
        if status not in {"NEW_SCRIPT", "QUEUED", "RUNNING"}:
            raise RuntimeError(f"Kaggle {notebook}/{version}: {status} {job.failure_message}")
        time.sleep(45)


def read_epoch(output_ref, staging):
    files = kaggle.api.kernels_list_files(output_ref).files
    if not REQUIRED_OUTPUTS <= {item.name for item in files}:
        raise RuntimeError(f"Faltan checkpoints de {output_ref}.")
    for attempt in range(4):
        try:
            kaggle.api.kernels_output(output_ref, str(staging), file_pattern=r"^lmvd_run/history\.csv$")
            break
        except RequestException:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    with (staging / "lmvd_run/history.csv").open(newline="") as stream:
        history = list(csv.DictReader(stream))
    epochs = [int(row["epoch"]) for row in history]
    if not epochs or epochs != list(range(1, len(epochs) + 1)):
        raise ValueError(f"Historial no consecutivo en {output_ref}.")
    return epochs[-1]


def verify_latest(notebook, expected_version):
    request = ApiGetKernelRequest()
    request.user_name, request.kernel_slug = notebook.split("/")
    with kaggle.api.build_kaggle_client() as client:
        response = client.kernels.kernels_api_client.get_kernel(request)
    if not response.metadata.is_private or response.metadata.current_version_number != expected_version:
        raise RuntimeError("Se esperaba que la versión de entrenamiento fuera la última versión privada.")


def available_gpu_seconds():
    with kaggle.api.build_kaggle_client() as client:
        statistics = client.kernels.kernels_api_client.get_accelerator_quota_statistics()
    quota = statistics.gpu_quota
    return int((quota.total_time_allowed - quota.time_used - quota.time_reserved).total_seconds())


def continue_run(args):
    version = args.version
    while True:
        verify_latest(args.notebook, version)
        output_ref = f"{args.notebook}/{version}"
        print(f"Esperando la salida de {output_ref}.", flush=True)
        wait_for_output(args.notebook, version)
        with tempfile.TemporaryDirectory(prefix="lmvd-kaggle-session-") as temporary:
            staging = Path(temporary)
            epoch = read_epoch(output_ref, staging)
            print(f"Salida privada confirmada: {output_ref}, época {epoch}/225.", flush=True)
            if epoch >= 225:
                return
            if args.through_epoch and epoch >= args.through_epoch:
                return
            remaining = available_gpu_seconds()
            if remaining < 1800:
                print(f"Pausa con {remaining} segundos de cuota GPU disponibles.", flush=True)
                return
            verify_latest(args.notebook, version)
            stop = min(epoch + 1, 225)
            max_seconds = min(3600, remaining - 300)
            build(argparse.Namespace(
                output=staging / "mmfformer_lmvd.ipynb",
                mode="train", kernel=args.notebook, backup=args.backup,
                persistence="output", backup_input=None, previous_notebook=output_ref,
                expected_previous_epoch=epoch, dataset=args.dataset, manifest_sha256=args.manifest_sha256,
                zip_sha256=None, precision="auto", allow_precision_change=False,
                stop_after_epoch=stop, session_hours=(max_seconds - 120) / 3600,
            ))
            result = kaggle.api.kernels_push(str(staging), str(max_seconds), args.accelerator)
            if result.error or result.invalid_kernel_sources or result.invalid_dataset_sources:
                raise RuntimeError(f"Kaggle rechazó la reanudación: {result.error} "
                                   f"{result.invalid_kernel_sources} {result.invalid_dataset_sources}")
            if result.version_number != version + 1:
                raise RuntimeError(f"Kaggle devolvió la versión inesperada {result.version_number}.")
            version = result.version_number
            print(f"Iniciada la época {stop} en {args.notebook}/{version}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", help="Propietario y nombre del notebook privado")
    parser.add_argument("version", type=int, help="Versión inicial activa o completada")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--backup", metavar="OWNER/DATASET")
    parser.add_argument("--accelerator", default="NvidiaTeslaT4")
    parser.add_argument("--through-epoch", type=int)
    continue_run(parser.parse_args())
