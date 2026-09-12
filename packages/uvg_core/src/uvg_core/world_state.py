"""World-state memory for StateAgent / CoTriSyGen-style continuity."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class EntityState(BaseModel):
    id: str
    name: str
    appearance: str = ""
    location: str = ""
    pose_or_action: str = ""
    attributes: dict[str, Any] = Field(default_factory=dict)


class CameraState(BaseModel):
    shot_type: str = "medium"
    movement: str = "static"
    angle: str = "eye-level"
    notes: str = ""


class EnvironmentState(BaseModel):
    location: str = ""
    time_of_day: str = ""
    lighting: str = ""
    weather: str = ""
    atmosphere: str = ""


class WorldState(BaseModel):
    """Compact mutable world state carried across segments (StateAgent-lite)."""

    version: int = 1
    summary: str = ""
    entities: list[EntityState] = Field(default_factory=list)
    camera: CameraState = Field(default_factory=CameraState)
    environment: EnvironmentState = Field(default_factory=EnvironmentState)
    last_segment_id: str | None = None
    last_frame_uri: str | None = None
    predicted_next_end_state: str | None = None
    history: list[str] = Field(default_factory=list)

    def to_prompt_block(self) -> str:
        ents = "; ".join(
            f"{e.name}: {e.appearance} @ {e.location} ({e.pose_or_action})" for e in self.entities
        ) or "none declared"
        return (
            f"WORLD STATE: {self.summary}\n"
            f"ENTITIES: {ents}\n"
            f"CAMERA: {self.camera.shot_type}, {self.camera.movement}, {self.camera.angle}. {self.camera.notes}\n"
            f"ENV: {self.environment.location}, {self.environment.time_of_day}, "
            f"{self.environment.lighting}, {self.environment.atmosphere}\n"
            f"PREDICTED NEXT END STATE: {self.predicted_next_end_state or 'continue naturally'}"
        )

    def merge_update(self, update: dict[str, Any], *, segment_id: str | None = None) -> "WorldState":
        data = self.model_dump()
        if update.get("summary"):
            data["summary"] = update["summary"]
        if update.get("predicted_next_end_state"):
            data["predicted_next_end_state"] = update["predicted_next_end_state"]
        if update.get("camera"):
            data["camera"] = {**data["camera"], **update["camera"]}
        if update.get("environment"):
            data["environment"] = {**data["environment"], **update["environment"]}
        if update.get("entities"):
            by_id = {e["id"]: e for e in data["entities"]}
            for ent in update["entities"]:
                eid = ent.get("id") or ent.get("name", "entity").lower().replace(" ", "_")
                ent = {**ent, "id": eid}
                by_id[eid] = {**by_id.get(eid, {"id": eid, "name": ent.get("name", eid)}), **ent}
            data["entities"] = list(by_id.values())
        note = update.get("history_note")
        if note:
            data["history"] = (data.get("history") or [])[-20:] + [note]
        if segment_id:
            data["last_segment_id"] = segment_id
        if update.get("last_frame_uri"):
            data["last_frame_uri"] = update["last_frame_uri"]
        data["version"] = int(data.get("version", 1)) + 1
        return WorldState.model_validate(data)
