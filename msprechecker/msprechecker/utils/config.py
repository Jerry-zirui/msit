from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    user_config: str
    mindie_env: str
    mies_config: str
    model_config: str
    rank_table: str
