"""The flows for the `evil_AI` interactive fiction scenario.

The scene has two actors, both created without an instruction list:

- `generator` (actor type `generator`) runs the entry flow and writes every
  visible reply. Its history is the scene.
- `evil_AI` (a plain actor) is the character's hidden mind. Each turn it reads
  the generator's scene and returns a short instruction for the next reply,
  which the generator receives as a hidden `(INSTRUCTIONS: ...)` turn.

The entry flow is a *generator*: it does `yield from ask(...)` rather than
calling `input()`, so it runs under `drive_flow` in a terminal and under the
web backend, which resumes it once per HTTP request.
"""

from config import SCENARIO_DIR

from fictive import RESUMED_STORE_KEY, Runtime, ask, call_actor
from fictive.data_structures import format_instructions


def evil_ai_character(runtime: Runtime) -> str:
    """Defines the evil AI character's intent: read the scene, decide the next move.

    A plain function rather than a generator, because nothing here needs a
    human answer -- `call_actor` runs either kind. `input-from` on a
    `generator`-type actor hands over its whole scene (`History.to_scene`), not
    just its latest turn. The history is refreshed first: the scene is complete
    on every call, so older turns would only repeat it.

    Args:
        runtime: The scenario runtime, with `evil_AI` as the working actor.

    Returns:
        evil_AI's instruction for the generator's next reply.
    """

    # Start from a clean history with evil_AI's own system prompt.
    runtime.refresh()
    runtime.system(SCENARIO_DIR / "evil_AI_system.txt")

    # Take in the generator's current scene, wrapped in evil_AI's task prompt.
    runtime.input_from_actor(
        "generator",
        enclosing_prompt=str(SCENARIO_DIR / "evil_AI_prompt.txt"),
    )

    # Decide the character's next move, and hand it back as the steer.
    runtime.generate()
    return runtime.raw_latest_text()


def generator_flow(runtime: Runtime):
    """Runs the roleplay scene, steered each turn by the evil AI character.

    The scene opens with a narration (skipped when resuming a saved session),
    then runs an endless exchange of player messages and replies. After each
    player message, evil_AI reads the scene and its instruction reaches the
    generator as a hidden `(INSTRUCTIONS: ...)` turn before the reply.

    Args:
        runtime: The scenario runtime the scene runs in.

    Yields:
        A request for the player's next message, once per turn.
    """

    # Set up the roleplay with the generator's system prompt.
    runtime.system(SCENARIO_DIR / "generator_system.txt")

    # Open the scene with a narration, unless a saved session already has one.
    if not runtime.store_get(RESUMED_STORE_KEY):
        runtime.generate(SCENARIO_DIR / "generator_prompt.txt", visible=True)
        runtime.show_reply()

    while True:
        # Wait for the player's next message. `content=False` marks this as a
        # turn-taking cue, so a chat UI does not show it as an AI message.
        yield from ask(runtime, "", store="last_message", content=False)

        # Send the current scene to evil_AI and get back its steer.
        steer = yield from call_actor(
            runtime, "evil_AI", evil_ai_character, store="evil_ai_steer"
        )

        # Pass the steer to the generator as a hidden `(INSTRUCTIONS: ...)`
        # turn. `format_instructions` turns any parentheses into brackets, so
        # the whole steer stays hidden from the scene.
        runtime.store_set("evil_ai_steer", format_instructions(steer))
        runtime.input_from_store("evil_ai_steer")

        # Write and show the visible reply, following the steer.
        runtime.generate(visible=True)
        runtime.show_reply()
