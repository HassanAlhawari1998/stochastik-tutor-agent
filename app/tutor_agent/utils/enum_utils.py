from enum import StrEnum
from typing import TypeVar

EnumT = TypeVar("EnumT", bound=StrEnum)


def _as_enum(enum_type: type[EnumT], value: object) -> EnumT | None:
    if value is None:
        return None

    try:
        return enum_type(str(value))
    except ValueError:
        return None