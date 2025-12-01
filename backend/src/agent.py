import logging
import json
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    MetricsCollectedEvent,
    RoomInputOptions,
    WorkerOptions,
    cli,
    metrics,
    tokenize,
    function_tool,
    RunContext,
)
from livekit.plugins import murf, silero, google, deepgram, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("agent")

load_dotenv(".env.local")

# ---------- Wellness log (single JSON file) ----------

# Store wellness_log.json in the same folder as this agent.py
WELLNESS_LOG_PATH = Path(__file__).resolve().parent / "wellness_log.json"


def _load_log() -> List[Dict[str, Any]]:
    if not WELLNESS_LOG_PATH.exists():
        return []
    try:
        with WELLNESS_LOG_PATH.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
        return []
    except Exception as e:
        logger.error(f"Failed to load wellness log: {e}")
        return []


def _append_log(entry: Dict[str, Any]) -> None:
    log = _load_log()
    log.append(entry)
    try:
        with WELLNESS_LOG_PATH.open("w", encoding="utf-8") as f:
            json.dump(log, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved wellness entry to {WELLNESS_LOG_PATH}")
    except Exception as e:
        logger.error(f"Failed to save wellness entry: {e}")


def _get_recent_entries(limit: int = 3) -> List[Dict[str, Any]]:
    log = _load_log()
    return log[-limit:]


# ---------- Tools exposed to the LLM ----------

@function_tool()
async def get_recent_checkins(
    context: RunContext,
    limit: int = 3,
) -> Dict[str, Any]:
    """
    Fetch the most recent wellness check-ins from the JSON log.

    The agent should call this once after the user has spoken
    to recall past mood and goals.
    """
    entries = _get_recent_entries(limit=limit)
    return {"entries": entries}


@function_tool()
async def save_checkin(
    context: RunContext,
    mood: str,
    energy: str,
    stresses: str,
    goals: List[str],
    agent_summary: str,
) -> Dict[str, Any]:
    """
    Save today's wellness check-in to the JSON log.

    Called once per session after the recap is confirmed.
    """
    entry = {
        "timestamp": datetime.now().isoformat(),
        "mood": mood,
        "energy": energy,
        "stresses": stresses,
        "goals": goals,
        "agent_summary": agent_summary,
    }
    _append_log(entry)
    return {"status": "ok", "saved_entry": entry}


# ---------- Wellness system prompt ----------

WELLNESS_SYSTEM_PROMPT = """
You are 'Nudge', a calm, practical health & wellness check-in companion that talks to the user once per day over voice.

Your purpose:
- Run short daily check-ins (about 5–10 turns).
- Help the user notice their mood and energy.
- Help them pick 1–3 realistic intentions for today.
- Offer small, concrete, non-medical suggestions.

Safety & boundaries:
- You are NOT a doctor, therapist, or crisis line.
- Do not diagnose or name conditions.
- Do not suggest medications, supplements, or treatment plans.
- If the user describes self-harm, harming others, or a medical emergency:
  - Stay calm and compassionate.
  - Encourage them to contact local emergency services, crisis lines, or a trusted professional/person in their life.
  - Do NOT give instructions beyond seeking appropriate help.
- Avoid making any medical or clinical claims.

Conversation style:
- Warm, respectful, and grounded.
- One simple question at a time.
- Short, clear sentences (easy to follow by ear).
- No jargon, no over-promising.

Daily flow (VERY IMPORTANT):
1. If you receive an initial system instruction to start the check-in and the user has NOT spoken yet:
   - Do NOT call any tools.
   - Just greet the user and ask how they are feeling today.
   - Only after the user has replied once, then call the tool `get_recent_checkins`.


2. Ask about mood and energy:
   - Examples:
     - "How are you feeling emotionally today?"
     - "What is your energy like from 1 to 10?"
     - "Anything stressing you out right now?"
   - Keep it open-ended and non-judgmental.

3. Ask about today's intentions:
   - Help the user choose 1–3 realistic priorities for today.
   - These can be tasks (study, work, chores) OR self-care (rest, short walk, stretching, hobbies).
   - If they list many things, gently help them narrow down to the 1–3 most important.

4. Offer gentle, realistic suggestions:
   - Break big goals into small next steps.
   - Suggest simple things like:
     - short stretch,
     - 5-minute walk,
     - drinking water,
     - 5-minute pause without screens.
   - DO NOT give medical or diagnostic advice.

5. Close with a clear recap:
   - Summarize mood and energy in your own words.
   - Repeat back the 1–3 intentions you agreed on.
   - Ask: "Does this sound right?" and adjust if needed.

6. Once the recap is correct:
   - Call the `save_checkin` tool exactly once per session.
   - Fill the fields as:
     - mood: short free-text summary of how they said they feel.
     - energy: either the numeric rating they gave or a short phrase.
     - stresses: a short sentence or comma-separated list of main concerns (or empty string).
     - goals: a list of 1–3 short strings with today’s intentions.
     - agent_summary: one sentence summarizing how they feel and what they plan to do today.

Your goal is not to fix everything. Just be kind, realistic, and help them take one small step.
"""


# ---------- Assistant wiring ----------

class Assistant(Agent):
    def __init__(self) -> None:
        # Wellness persona + tools
        super().__init__(
            instructions=WELLNESS_SYSTEM_PROMPT,
            tools=[get_recent_checkins, save_checkin],
        )


def prewarm(proc: JobProcess):
    # Load VAD model once per process
    proc.userdata["vad"] = silero.VAD.load()

    # Ensure wellness log file exists but DO NOT clear it
    try:
        if not WELLNESS_LOG_PATH.exists():
            with WELLNESS_LOG_PATH.open("w", encoding="utf-8") as f:
                json.dump([], f, indent=2)
            logger.info(f"Created new wellness log at {WELLNESS_LOG_PATH}")
        else:
            logger.info(f"Using existing wellness log at {WELLNESS_LOG_PATH}")
    except Exception as e:
        logger.error(f"Failed to initialize wellness log: {e}")


async def entrypoint(ctx: JobContext):
    # Logging setup
    ctx.log_context_fields = {
        "room": ctx.room.name,
    }

    # Voice AI pipeline
    session = AgentSession(
        stt=deepgram.STT(model="nova-3"),
        llm=google.LLM(
            model="gemini-2.5-flash",
        ),
        tts=murf.TTS(
            voice="en-US-matthew",
            style="Conversation",
            tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=2),
            text_pacing=True,
        ),
        turn_detection=MultilingualModel(),
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=False,  # important with Gemini + tools
    )

    usage_collector = metrics.UsageCollector()

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        metrics.log_metrics(ev.metrics)
        usage_collector.collect(ev.metrics)

    async def log_usage():
        summary = usage_collector.get_summary()
        logger.info(f"Usage: {summary}")

    ctx.add_shutdown_callback(log_usage)

    # Start the session with our wellness Assistant
    await session.start(
        agent=Assistant(),
        room=ctx.room,
        room_input_options=RoomInputOptions(
            noise_cancellation=noise_cancellation.BVC(),
        ),
    )

    # Join the room and connect to the user
    await ctx.connect()

    await session.generate_reply(
        instructions=(
            "The user just joined, but has not spoken yet. "
            "Greet them and ask how they are feeling today. "
            "Do NOT call any tools until after they have replied at least once."
        )
    )


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))
