import os
import tempfile
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import xarray as xr
import zarr
from dotenv import find_dotenv, load_dotenv
from moto import mock_aws

from water_column_sonar_processing.aws import S3Manager
from water_column_sonar_processing.model import ZarrManager
from water_column_sonar_processing.utility import Constants


#######################################################
def setup_module():
    print("setup")
    env_file = find_dotenv(".env-test")
    load_dotenv(dotenv_path=env_file, override=True)


def teardown_module():
    print("teardown")


# @pytest.fixture(scope="module")
# def moto_server():
#     """Fixture to run a mocked AWS server for testing."""
#     # Note: pass `port=0` to get a random free port.
#     server = ThreadedMotoServer(port=0)
#     server.start()
#     host, port = server.get_host_and_port()
#     yield f"http://{host}:{port}"
#     server.stop()


# The event loop scope for asynchronous fixtures will default to the fixture caching scope. Future versions of pytest-asyncio will default the loop scope for asynchronous fixtures to function scope. Set the default fixture loop scope explicitly in order to avoid unexpected behavior in the future.
# Valid fixture loop scopes are: "function", "class", "module", "package", "session"
@pytest.fixture(scope="function")
def zarr_manager_tmp_path(test_path):
    return test_path["ZARR_MANAGER_TEST_PATH"]


#######################################################
# @pytest.mark.skip(reason="no way of currently testing this")
# @mock_aws
# def test_create_zarr_store(zarr_manager_tmp_path):
#     pass
#
# @pytest.mark.skip(reason="no way of currently testing this")
# @mock_aws
# def test_open_s3_zarr_store_with_zarr(zarr_manager_tmp_path):
#     pass
#
# @pytest.mark.skip(reason="no way of currently testing this")
# @mock_aws
# def test_open_s3_zarr_store_with_xarray(zarr_manager_tmp_path):
#     pass


# TODO: this does not test opening a zarr store in s3, add a test
@mock_aws
def test_zarr_manager():
    # create in a temporary directory and then check there
    tempdir = tempfile.TemporaryDirectory()
    # Tests creating model store and opening with both xarray and
    # model libraries
    # temporary_directory = "/tmp"  # str(tmp_path)
    ship_name = "test_ship"
    cruise_name = "test_cruise"
    sensor_name = "EK60"
    frequencies = [18_000, 38_000, 70_000, 120_000]

    zarr_manager = ZarrManager()
    zarr_manager.create_zarr_store(
        path=tempdir.name,  # This is created in test_resources/zarr_manager/test_cruise.zarr
        ship_name=ship_name,
        cruise_name=cruise_name,  # TODO: just pass stem
        sensor_name=sensor_name,
        frequencies=frequencies,
        width=1201,  # number of ping samples recorded
        # min_echo_range=0.50,
        max_echo_range=250.00,  # maximum depth found in cruise
        # cruise_min_epsilon=0.50,
        calibration_status=True,
    )

    assert os.path.exists(f"{tempdir.name}/{cruise_name}.zarr")

    # TODO: copy to s3 bucket...

    cruise_zarr = zarr.open_group(
        store=f"{tempdir.name}/{cruise_name}.zarr",
        mode="r+",
        # zarr_format=3,
    )
    print(cruise_zarr.info)

    sv = cruise_zarr.get_array("Sv")
    assert sv.shape == (
        1251,
        1201,
        len(frequencies),
    )  # (depth, time, frequency)
    assert sv.chunks == (
        Constants.TILE_SIZE.value,
        Constants.TILE_SIZE.value,
        1,
    )  # TODO: use enum?

    # Open Zarr store with Xarray
    # TODO: move to separate test
    # kwargs = {"consolidated": False}
    file_xr = xr.open_zarr(
        store=f"{tempdir.name}/{cruise_name}.zarr", consolidated=False
    )
    print(file_xr)

    # for newly initialized model store all the timestamps will be 0 epoch time
    assert file_xr.time.values[0] == np.datetime64("1970-01-01T00:00:00.000000000")
    assert str(file_xr.time.values[0].dtype) == "datetime64[ns]"

    # TODO: test to ensure the dimensions are in proper order
    assert file_xr.Sv.dims == ("depth", "time", "frequency")
    assert file_xr.Sv.shape == (1251, 1201, 4)

    assert file_xr.attrs["processing_software_name"] == "echofish"
    assert file_xr.attrs[
        "calibration_status"
    ]  # Note: calibration status default is False
    assert file_xr.attrs["ship_name"] == "test_ship"
    assert file_xr.attrs["cruise_name"] == "test_cruise"
    assert file_xr.attrs["sensor_name"] == "EK60"
    # TODO: try to get this working again at some point
    # current_project_version = importlib.metadata.version(
    #     "water-column-sonar-processing"
    # )
    # assert file_xr.attrs["processing_software_version"] == current_project_version

    # assert file_xr.Sv.dtype == "float32"
    assert file_xr.Sv.dtype == np.float16  # np.int8
    assert file_xr.latitude.dtype == np.float32
    assert file_xr.longitude.dtype == np.float32
    assert file_xr.depth.dtype == np.float32
    assert file_xr.time.dtype == "<M8[ns]"
    assert file_xr.frequency.dtype == "uint64"
    assert file_xr.bottom.dtype == np.float16

    # TODO: test depths
    # TODO: test compression
    tempdir.cleanup()


@mock_aws
def test_open_zarr_with_zarr_read_write():
    tempdir = tempfile.TemporaryDirectory()

    # TODO: open with model python library and check format
    test_bucket_name = os.environ.get("OUTPUT_BUCKET_NAME")

    # create a bucket
    s3_manager = S3Manager()
    s3_manager.create_bucket(bucket_name=test_bucket_name)

    # initialize model store
    ship_name = "test_ship"
    cruise_name = "test_cruise"
    sensor_name = "test_sensor"

    zarr_manager = ZarrManager()
    zarr_path = zarr_manager.create_zarr_store(
        path=tempdir.name,
        ship_name=ship_name,
        cruise_name=cruise_name,
        sensor_name=sensor_name,
        frequencies=[18_000, 38_000, 70_000, 120_000],
        width=1201,  # number of ping samples recorded
        # min_echo_range=0.5,
        max_echo_range=250.0,  # maximum depth found in cruise
        # cruise_min_epsilon=0.5,
        calibration_status=True,
    )

    # TODO: copy store to bucket
    print(zarr_path)

    # TODO: open model store with model
    # pass

    tempdir.cleanup()


#######################################################
@mock_aws
def test_open_zarr_with_xarray():
    # TODO: open with xarray
    #  [1] check timestamps are in proper format
    #  [2] check that lat/lons are formatted (need dataset)
    #  [3] check
    # TODO: open with model python library and check format
    ship_name = "Okeanos_Explorer"
    cruise_name = "EX1404L2"
    sensor_name = "EK60"
    # file_name = "EX1404L2_EK60_-D20140908-T020733.raw"

    # temporary_directory = "/tmp"  # str(tmp_path)

    bucket_name = os.environ.get("OUTPUT_BUCKET_NAME")

    # create a bucket
    s3_manager = S3Manager()
    s3_manager.create_bucket(bucket_name=bucket_name)

    # initialize model store
    # zarr_name = f"{cruise_name}.model"
    # min_echo_range = 0.50
    max_echo_range = 250.0

    zarr_manager = ZarrManager()

    tmp_path = TemporaryDirectory()

    zarr_manager.create_zarr_store(
        path=tmp_path.name,
        ship_name=ship_name,
        cruise_name=cruise_name,
        sensor_name=sensor_name,
        frequencies=[18_000, 38_000, 70_000, 120_000],
        width=1201,
        max_echo_range=max_echo_range,
        # cruise_min_epsilon=min_echo_range,
        calibration_status=True,
    )

    # copy store to bucket
    # TODO: create function to get list of files in model store
    # s3_manager.upload_files_to_bucket(
    #       local_path,  # TODO: change to path
    #       s3_path
    # )

    # open model store with model

    # assert root.Sv.shape == (501, 1201, 4)
    print("done")


#######################################################
# @mock_s3
# def test_write_zarr_with_synchronizer(tmp_path):
#     pass


#######################################################
### Test 1 of 5 for depth values ###
def test_get_depth_values_shallow_and_small_epsilon():
    zarr_manager = ZarrManager()
    depths = zarr_manager.get_depth_values(
        max_echo_range=101,
        cruise_min_epsilon=0.17,
    )
    assert len(depths) == 595
    assert depths[0] == 0.0
    assert depths[-1] == 101


### Test 2 of 5 for depth values ###
def test_get_depth_values_shallow_and_large_epsilon():
    zarr_manager = ZarrManager()
    depths = zarr_manager.get_depth_values(
        max_echo_range=24,
        cruise_min_epsilon=1.31,
    )
    assert len(depths) == 19
    assert depths[0] == 0.0  # 1.31
    assert depths[-1] == 24


### Test 3 of 5 for depth values ###
def test_get_depth_values_deep_and_small_epsilon():
    zarr_manager = ZarrManager()
    depths = zarr_manager.get_depth_values(
        max_echo_range=221.1,
        cruise_min_epsilon=0.11,
    )
    assert len(depths) == 2019
    assert depths[0] == 0.0
    assert depths[-1] == 222.0  # TODO: do we want this to be np.ceil(x)


### Test 4 of 5 for depth values ###
def test_get_depth_values_deep_and_large_epsilon():
    zarr_manager = ZarrManager()
    depths = zarr_manager.get_depth_values(
        max_echo_range=222.2,
        cruise_min_epsilon=1.31,  # int((222.2 - 1.31) / 1.31) + 1 = 169
    )  # 1.31 + 169*1.31 = 222.70
    assert len(depths) == 171
    assert depths[0] == 0
    # TODO: would it be better to have whole numbers?
    assert depths[-1] == 223.0


### Test 5 of 5 for depth values ###
def test_get_depth_values_half_meter():
    zarr_manager = ZarrManager()
    depths = zarr_manager.get_depth_values(
        max_echo_range=250.0,
        cruise_min_epsilon=0.50,
    )
    assert len(depths) == 501
    assert depths[0] == 0
    assert depths[-1] == 250


def test_get_depth_values_half_meter_shallow():
    zarr_manager = ZarrManager()
    depths = zarr_manager.get_depth_values(
        max_echo_range=2.0,
        cruise_min_epsilon=0.50,
    )
    assert len(depths) == 5
    assert depths[0] == 0
    assert depths[-1] == 2.0


#######################################################
#######################################################
