# https://docs.pydantic.dev/latest/ for validation if input file has a valid format
import typing as t
from pydantic import BaseModel, ValidationError, Field, validator
from pathlib import Path
import yaml


class SubConfigDatabaseConfig(BaseModel):
    name: str = Field(...)
    limit: int = Field(None, gt=0)


class SubConfig(BaseModel):
    enabled: bool = Field(True)
    rows: int = Field(None, gt=0)
    source: Path = Field(...)
    dbs: t.List[SubConfigDatabaseConfig] = Field(...)
    algo: t.List[str] = Field(...)
    mode: str = Field("relationship", description="Mode of matching: 'rel' or 'schema'")

    @validator("mode")
    def validate_mode(cls, v):
        if v not in {"rel", "schema"}:
            raise ValueError("mode must be either 'rel' or 'schema'")
        return v

class RuntimeConfiguration(BaseModel):
    input_root: Path = Field(...)
    output_root: Path = Field(...)
    config: t.List[SubConfig] = Field(...)


def parse(config_file_path: str) -> RuntimeConfiguration:
    r"""
    load of config-file, parse and validation of configuration
    :param config_file_path: path to input .yaml file
    :return: parsed and validated configuration
    """
    with open(config_file_path, 'r') as fp:
        raw_config = yaml.safe_load(fp)
    try:
        return RuntimeConfiguration.parse_obj(raw_config)
    except ValidationError as e:
        print(e)
        exit(1)
