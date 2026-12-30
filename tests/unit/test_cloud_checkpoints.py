"""Local-first restoration and safe publication of GCS model checkpoints."""

import base64
from types import SimpleNamespace
from unittest.mock import Mock

import google_crc32c
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import pytest

from jaxpt import checkpointers as cp


PREFIX = "tiny/checkpoints/run/checkpoint-2.pt/"


def blob(name, data=b"data"):
    obj = Mock(size=len(data), generation=123)
    obj.name = PREFIX + name
    obj.crc32c = base64.b64encode(
        google_crc32c.Checksum(data).digest()
    ).decode()

    def download(stream, *, if_generation_match, raw_download, **kwargs):
        assert if_generation_match == obj.generation
        assert raw_download
        stream.write(data)

    obj.download_to_file.side_effect = download
    return obj


@pytest.fixture
def cloud(monkeypatch, tmp_path):
    client = Mock()
    monkeypatch.setattr(cp.storage, "Client", client)
    model = Mock()
    config = SimpleNamespace(name="tiny")
    target = tmp_path / PREFIX

    def load():
        return cp.load_checkpoint_from_gcloud(
            model, config, tmp_path, "bucket", "run", 2, None
        )

    return SimpleNamespace(
        client=client,
        listing=client.return_value.list_blobs,
        model=model,
        config=config,
        target=target,
        load=load,
    )


@pytest.fixture
def remote(cloud, tmp_path):
    source = tmp_path / "source"
    with ocp.StandardCheckpointer() as writer:
        writer.save(source, {"weights": jnp.arange(4)})
        writer.wait_until_finished()
    objects = {
        path.relative_to(source).as_posix(): blob(
            path.relative_to(source).as_posix(), path.read_bytes()
        )
        for path in source.rglob("*")
        if path.is_file()
    }
    cloud.listing.return_value = objects.values()
    return objects


def test_destination_mesh_reaches_local_and_cloud_loaders(cloud, remote, tmp_path):
    mesh = object()
    cp.load_checkpoint(cloud.model, tmp_path, cloud.config, "run", 2, None, mesh=mesh)
    assert cloud.model.from_checkpoint.call_args.kwargs == {"mesh": mesh}
    # Exercise both the initial download and the subsequent local cache hit.
    for _ in range(2):
        cp.load_checkpoint_from_gcloud(
            cloud.model, cloud.config, tmp_path, "bucket", "run", 2, None, mesh=mesh
        )
        assert cloud.model.from_checkpoint.call_args.kwargs == {"mesh": mesh}
    assert cloud.model.from_checkpoint.call_count == 3
    cloud.listing.assert_called_once()


def test_local_hit_never_contacts_gcs(cloud):
    cloud.target.mkdir(parents=True)
    assert cloud.load() is cloud.model.from_checkpoint.return_value
    cloud.client.assert_not_called()


@pytest.mark.parametrize(
    "error", [ValueError, PermissionError, FileNotFoundError, KeyboardInterrupt]
)
def test_local_restore_failure_is_not_a_cache_miss(cloud, error):
    cloud.target.mkdir(parents=True)
    marker = cloud.target / "_METADATA"
    marker.write_bytes(b"original")
    cloud.model.from_checkpoint.side_effect = error("restore failed")
    with pytest.raises(error, match="restore failed"):
        cloud.load()
    cloud.client.assert_not_called()
    assert marker.read_bytes() == b"original"


def test_missing_checkpoint_restored_before_publication(cloud, remote):
    def restore(path, rngs, config):
        assert not cloud.target.exists()
        with ocp.StandardCheckpointer() as reader:
            return reader.restore(
                path, target={"weights": jnp.zeros(4, jnp.int32)}
            )

    cloud.model.from_checkpoint.side_effect = restore
    np.testing.assert_array_equal(cloud.load()["weights"], np.arange(4))
    cloud.listing.assert_called_once_with("bucket", prefix=PREFIX)
    for name, obj in remote.items():
        obj.download_to_file.assert_called_once()
        assert (cloud.target / name).stat().st_size == obj.size


@pytest.mark.parametrize(
    "bad_name",
    [
        "../other",
        "/absolute",
        "d/../../escape",
        "unexpected",
        "d//file",
        "other-prefix",
    ],
)
def test_invalid_listing_rejected_before_download(cloud, remote, bad_name):
    bad = blob(bad_name)
    if bad_name == "other-prefix":
        bad.name = "elsewhere/_METADATA"
    remote[bad_name] = bad
    with pytest.raises(ValueError):
        cloud.load()
    for obj in remote.values():
        obj.download_to_file.assert_not_called()
    assert not cloud.target.exists()


@pytest.mark.parametrize("missing", [None, "_METADATA", "manifest.ocdbt"])
def test_empty_or_incomplete_listing(cloud, remote, missing):
    if missing is None:
        remote.clear()
    else:
        del remote[missing]
    with pytest.raises((FileNotFoundError, ValueError)):
        cloud.load()
    cloud.model.from_checkpoint.assert_not_called()
    assert not cloud.target.exists()


@pytest.mark.parametrize("failure", ["partial", "size", "checksum", "restore"])
def test_failed_download_or_restore_keeps_prior_checkpoint(
    cloud, remote, failure
):
    prior = cloud.target.with_name("checkpoint-1.pt")
    prior.mkdir(parents=True)
    (prior / "weights").write_bytes(b"original")
    obj = remote["_METADATA"]
    if failure == "partial":

        def interrupt(stream, **kwargs):
            stream.write(b"partial")
            raise OSError("transfer failed")

        obj.download_to_file.side_effect = interrupt
    elif failure == "size":
        obj.size += 1
    elif failure == "checksum":
        obj.crc32c = "AAAAAA=="
    else:
        cloud.model.from_checkpoint.side_effect = ValueError(
            "invalid checkpoint"
        )
    with pytest.raises((OSError, ValueError)):
        cloud.load()
    assert list(prior.parent.iterdir()) == [prior]
    assert (prior / "weights").read_bytes() == b"original"
    if failure != "restore":
        cloud.model.from_checkpoint.assert_not_called()


def test_concurrent_empty_directory_is_never_replaced(cloud, remote):
    def restore(path, rngs, config):
        cloud.target.mkdir()

    cloud.model.from_checkpoint.side_effect = restore
    with pytest.raises(FileExistsError):
        cloud.load()
    assert list(cloud.target.iterdir()) == []


def test_symlinked_run_cannot_redirect_downloads(cloud, tmp_path):
    outside = tmp_path / "unrelated"
    outside.mkdir()
    cloud.target.parent.parent.mkdir(parents=True)
    cloud.target.parent.symlink_to(outside, target_is_directory=True)
    with pytest.raises((OSError, ValueError)):
        cloud.load()
    cloud.client.assert_not_called()
    assert not list(outside.iterdir())


def test_duplicate_object_rejected_before_download(cloud, remote):
    cloud.listing.return_value = [*remote.values(), remote["_METADATA"]]
    with pytest.raises(ValueError, match="duplicate"):
        cloud.load()
    for obj in remote.values():
        obj.download_to_file.assert_not_called()


def test_insufficient_space_rejected_before_download(
    cloud, remote, monkeypatch
):
    monkeypatch.setattr(
        cp.shutil, "disk_usage", lambda path: SimpleNamespace(free=0)
    )
    with pytest.raises(OSError, match="Insufficient space"):
        cloud.load()
    for obj in remote.values():
        obj.download_to_file.assert_not_called()
    assert not cloud.target.exists()


@pytest.mark.parametrize("field", ["size", "generation", "crc32c"])
def test_incomplete_object_metadata_rejected(cloud, remote, field):
    setattr(remote["_METADATA"], field, None)
    with pytest.raises(ValueError, match="metadata"):
        cloud.load()
    for obj in remote.values():
        obj.download_to_file.assert_not_called()


def test_dangling_checkpoint_symlink_is_not_absent(cloud):
    cloud.target.parent.mkdir(parents=True)
    cloud.target.symlink_to("missing", target_is_directory=True)
    with pytest.raises(ValueError, match="Symlink"):
        cloud.load()
    cloud.client.assert_not_called()
    assert cloud.target.is_symlink()
