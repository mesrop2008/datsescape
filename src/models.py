"""Pydantic data models matching DatsEscape OpenAPI specification and rounds/logs APIs."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Coord = tuple[int, int]
Facing = Literal["up", "down", "left", "right"]
EquipKind = Literal["boots", "belt", "armor", "cap"]
BASE_SPEED = 8
BASE_DASH = 11
BOOTS_BONUS = 2
BOOST_BONUS = 3
MAX_SPEED = BASE_SPEED + BOOTS_BONUS
MAX_DASH = BASE_DASH + BOOTS_BONUS + BOOST_BONUS

BASE_MOUSE_SPEED = 8
BASE_DASH_RANGE = 11
BOOST_DASH_BONUS = 3
BOOTS_DASH_BONUS = 2


def to_coord(pair: list[int] | tuple[int, int]) -> Coord:
    return (int(pair[0]), int(pair[1]))


class MouseEquipment(BaseModel):
    armor: int = 0
    belt: int = 0
    boots: int = 0
    cap: int = 0


class MousePocket(BaseModel):
    cheese: int = 0
    coins: int = 0


class Mouse(BaseModel):
    id: str
    position: list[int]
    facing: str = "up"
    hp: int = 100
    speed: int = BASE_MOUSE_SPEED
    dashCooldown: int = 0
    immunityTurns: int = 0
    pocket: MousePocket = Field(default_factory=MousePocket)
    equipment: MouseEquipment = Field(default_factory=MouseEquipment)

    @model_validator(mode="after")
    def infer_missing_speed(self):
        # The API already includes boots. Only infer their bonus for a missing field.
        if "speed" not in self.model_fields_set and self.equipment.boots:
            self.speed = MAX_SPEED
        return self

    @property
    def pos(self) -> Coord:
        return to_coord(self.position)

    @property
    def max_coins(self) -> int:
        return 5 + (2 if self.equipment.belt > 0 else 0)

    @property
    def max_cheese(self) -> int:
        return 2 + (2 if self.equipment.belt > 0 else 0)

    @property
    def dash_range(self) -> int:
        # Base dash range is 11 steps (+2 with boots).
        return BASE_DASH_RANGE + (BOOTS_DASH_BONUS if self.equipment.boots > 0 else 0)

    @property
    def boosted_dash_range(self) -> int:
        # Boosted dash range is 14 steps (+2 with boots).
        return self.dash_range + BOOST_DASH_BONUS


class EnemyMouse(Mouse):
    teamId: str = ""
    position: list[int]
    facing: str = "up"
    hp: int = 100
    speed: int = BASE_MOUSE_SPEED
    dashCooldown: int = 0
    immunityTurns: int = 0
    pocket: MousePocket = Field(default_factory=MousePocket)
    equipment: MouseEquipment = Field(default_factory=MouseEquipment)
    seenBy: list[str] = Field(default_factory=list)
    walked: list[list[int]] = Field(default_factory=list)

    @property
    def max_dash(self) -> int:
        return self.boosted_dash_range if self.pocket.cheese else self.dash_range

    @property
    def dash_range(self) -> int:
        return BASE_DASH_RANGE + (BOOTS_DASH_BONUS if self.equipment.boots > 0 else 0)

    @property
    def boosted_dash_range(self) -> int:
        return self.dash_range + BOOST_DASH_BONUS

    @property
    def max_threat_range(self) -> int:
        return self.boosted_dash_range if self.pocket.cheese >= 1 else self.dash_range


class LootBag(BaseModel):
    position: list[int]
    coins: int = 0
    cheese: int = 0
    armor: int = 0
    belt: int = 0
    boots: int = 0
    cap: int = 0

    @field_validator("coins", "cheese", "armor", "belt", "boots", "cap", mode="before")
    @classmethod
    def _none_to_zero(cls, v: object) -> object:
        return 0 if v is None else v

    @property
    def pos(self) -> Coord:
        return to_coord(self.position)


class VisibleTrap(BaseModel):
    type: str = "ball"
    position: list[int]
    facing: str = "up"
    active: bool = True

    @property
    def pos(self) -> Coord:
        return to_coord(self.position)


class TrapEvent(BaseModel):
    mouseId: str
    position: list[int]
    type: str

    @property
    def pos(self) -> Coord:
        return to_coord(self.position)


class MoveResult(BaseModel):
    mouseId: str
    action: str = "wait"
    alive: bool = True
    completed: bool = True
    facing: str = "up"
    position: list[int] = Field(default_factory=list)
    reason: str = ""
    requested: int = 0
    steps: int = 0


class PlayerResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    roundId: str
    turnNo: int = 0
    nextTurnIn: float = 0.0
    mice: list[Mouse] = Field(default_factory=list)
    enemy: list[EnemyMouse] = Field(default_factory=list)
    evacuationCells: list[list[int]] = Field(default_factory=list)
    cells: list[list[int]] = Field(default_factory=list)
    walls: list[list[int]] = Field(default_factory=list)
    coins: list[list[int]] = Field(default_factory=list)
    cheese: list[list[int]] = Field(default_factory=list)
    bags: list[LootBag] = Field(default_factory=list)
    traps: list[VisibleTrap] = Field(default_factory=list)
    trapEvents: list[TrapEvent] = Field(default_factory=list)
    moves: list[MoveResult] = Field(default_factory=list)

    @field_validator(
        "mice",
        "enemy",
        "evacuationCells",
        "cells",
        "walls",
        "coins",
        "cheese",
        "bags",
        "traps",
        "trapEvents",
        "moves",
        mode="before",
    )
    @classmethod
    def _none_to_empty_list(cls, v: object) -> object:
        return [] if v is None else v

    def evacuated_ids(self) -> set[str]:
        """moves.alive is sampled before evacuation, mice after evacuation."""
        survivors = {m.id for m in self.mice}
        return {
            mv.mouseId for mv in self.moves
            if mv.alive and mv.mouseId not in survivors
            and mv.action != "recall" and mv.reason not in ("recalled", "dead", "invalid")
            and "alive" in mv.model_fields_set
        }


class CommandMouse(BaseModel):
    id: str
    path: Optional[list[list[int]]] = None
    facing: Optional[str] = None
    heal: Optional[int] = None
    target: Optional[str] = None
    boost: Optional[bool] = None
    equip: Optional[list[str]] = None

    def to_payload(self) -> dict:
        data = self.model_dump(exclude_none=True)
        data.pop("equip", None)
        return data


class CommandPlayer(BaseModel):
    roundId: str
    turnNo: int
    mice: list[CommandMouse] = Field(default_factory=list)
    recall: Optional[bool] = None
    changeRespawn: Optional[bool] = None

    def to_payload(self) -> dict:
        payload: dict = {
            "roundId": self.roundId,
            "turnNo": self.turnNo,
            "mice": [m.to_payload() for m in self.mice],
        }
        if self.recall is not None:
            payload["recall"] = self.recall
        if self.changeRespawn is not None:
            payload["changeRespawn"] = self.changeRespawn
        return payload


class PublicError(BaseModel):
    code: int = 0
    errors: list[str] = Field(default_factory=list)


class LogMessage(BaseModel):
    time: str = ""
    message: str = ""


class RoundInfo(BaseModel):
    name: str = ""
    status: str = ""
    startAt: str = ""
    endAt: str = ""
    duration: int = 0
    repeat: int = 0


class RoundsResponse(BaseModel):
    eventId: str = ""
    now: str = ""
    rounds: list[RoundInfo] = Field(default_factory=list)