import zipfile

import pytest
from helper import *


def make_zip(tmp_path):
    path = tmp_path / "test.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("a.txt", "aaa")
        z.writestr("dir/b.txt", "bb")
    return path


def test_expected_callback_value(tmp_path):
    # a Python callable as a std::function returning Expected<void>: returning means success
    names = []
    mrmesh.decompressZip(make_zip(tmp_path), lambda path, data: names.append(path))
    assert sorted(names) == ["a.txt", "dir/b.txt"]


def test_expected_callback_error(tmp_path):
    # an exception raised by the callable is the error, which stops the decompression
    def fail(path, data):
        raise ValueError(f"stop at {path}")

    with pytest.raises(RuntimeError, match="stop at "):
        mrmesh.decompressZip(make_zip(tmp_path), fail)
