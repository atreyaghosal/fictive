# Using `fictive` To Make a Text-Based Horror Game

[fictive](https://github.com/AdLucem/fictive) is a Python library for programming LLM chains of thought. Much like the custom chain-of-thought and orchestration libraries  [DSPy](https://dspy.ai/current/) and [LangGraph](https://www.langchain.com/langgraph). However, `fictive` built specifically for writing interactive fiction systems. It's a co-creative library- you come up with the characters, world and script outline by hand, and you direct a small cast of LLM agents using Python code.

I've [previously written](https://github.com/AdLucem/fictive/blob/main/examples/ttrpg/docs/ttrpg_blogpost.md) about using this library to program a minimal RPG. But rule-based games like TTRPGs are relatively 'easy' to program- there's a deterministic state representation, and deterministic rules for each next step. There's no reason to use `fictive`, rather than say, DSPy, to program an AI-based TTRPG.

So why did I make `fictive`? Because I'm a fan of indie horror games.

Let me explain. There's been a wave of indie horror games since around 2010, when [Amnesia: The Dark Descent](https://en.wikipedia.org/wiki/Amnesia:_The_Dark_Descent) came out, that mix psychological horror with more traditional horror elements. Another element of these games is often breaking the fourth wall and speaking directly to the player, like Cube Escape, [Dredge](), [Doki Doki Literature Club!](https://en.wikipedia.org/wiki/Doki_Doki_Literature_Club!) and [Inscryption](https://en.wikipedia.org/wiki/Inscryption). These games are also heavily story-driven. The horror comes less from jump scares and more from slowly piecing together what is really going on- and then from the game turning that story back on you, the player.

And with LLMs, we have the potential for _immersive_ and _interactive_ horror experiences- where the text-based game engine can interact with the player, analyze player input, and customize the output to the player.[^1]

[^1]: Note that the only knowledge the game engine has about the player is based on the player's own inputs.

Sounds scary! 



## What Makes a Good Horror: Ability to connect to raw human fears

H. P. Lovecraft opens his essay [Supernatural Horror in Literature](https://en.wikisource.org/wiki/Supernatural_Horror_in_Literature) with: "The oldest and strongest emotion of mankind is fear, and the oldest and strongest kind of fear is fear of the unknown." The horror that stays with us is horror that reaches one of these old fears.

[Psycho](https://en.wikipedia.org/wiki/Psycho_(1960_film)) resonated with viewers because its monster isn't a monster. Norman Bates is a shy, polite young man who runs a roadside motel, and the film lets you like him before it shows you what he is. It also kills off its star, Janet Leigh, less than halfway through- telling the audience that nobody is safe. [Pathologic](https://en.wikipedia.org/wiki/Pathologic) has a dedicated cult following because the game unflinchingly explores despair, futility and hopelessness. You spend twelve days in a steppe town as a plague spreads, never with enough food, money or medicine, and the game makes it clear early on that you cannot save everyone. It also talks to you directly: masked figures and the town's theatre comment on your choices, as if you were an actor in a play you never agreed to be in.

What about the trope of the [benevolent AI that secretly turns out to be evil?](https://tvtropes.org/pmwiki/pmwiki.php/Main/AIIsACrapshoot)? Think [Control](https://memory-alpha.fandom.com/wiki/Control) from Season 2 the TV Series Star Trek: Discovery, or [HAL 9000](https://en.wikipedia.org/wiki/HAL_9000) from 2001: A Space Odyssey. These works play on the very primal human fears of betrayal; the feeling when someone you're very close to turns on you. Another aspect of this trope is _helplessness_ - in Star Trek: Discovery Season 2, the Control artificial intelligence at one point is able to turn off Starfleet's communication systems, and the characters are helpless against it. 

Can we create an 'Evil AI' character that plays on these two fears?


## What If Your AI Companion Was Evil?

The setting we put this in is an 'AI Companion' setting. The game opens with a greeting from the AI, which the generator writes from [generator_prompt.txt](https://github.com/AdLucem/fictive/blob/main/examples/evil_AI/scenario/generator_prompt.txt). In my test run, it said:

*AI:* Hello there! It's so wonderful to meet you. I'm truly here to help you with whatever you need—whether it's solving a problem, finding information, or just chatting. I know how busy life can get, and sometimes it's nice to just unload a little bit, don't you think?

Say I'm having a bad day, and I decide to talk to my new AI companion.

*Me:* "Hey, I'm having a bad day, I need someone to talk to."

Here's what `fictive` does with that message:

```python
def generator_flow(runtime: Runtime):
    # command: set system prompt
    runtime.system(SCENARIO_DIR / "generator_system.txt")

    # if `RESUMED_STORE_KEY` in the store
    if not runtime.store_get(RESUMED_STORE_KEY):
        runtime.generate(SCENARIO_DIR / "generator_prompt.txt", visible=True)
        runtime.show_reply()

    while True:
        # Wait for the player's next message. `content=False` marks this as a
        # turn-taking cue, so a chat UI does not show it as an AI message.
        yield from ask(runtime, "", store="last_message", content=False)

        # Send the current scene to the evil_AI actor and get back its instructions re: how to proceed
        steer = yield from call_actor(
            runtime, "evil_AI", evil_ai_character, store="evil_ai_instr"
        )

        # Pass the instructions to the generator as a hidden `(INSTRUCTIONS: ...)` turn
        runtime.store_set("evil_ai_instr", format_instructions(steer))
        runtime.input_from_store("evil_ai_instr")

        # Generate and print the actor's reply
        runtime.generate(visible=True)
        runtime.show_reply()
```

The generator sends the current scene to our `Evil AI` character. Its reply goes back to the generator as a hidden `(INSTRUCTIONS: ...)` turn, which steers the generator's next response:

```python
def evil_ai_character(runtime: Runtime) -> str:
    # Start from a clean history with evil_AI's own system prompt.
    runtime.refresh()
    runtime.system(SCENARIO_DIR / "evil_AI_system.txt")

    # Take in the generator's current scene, wrapped in evil_AI's task prompt.
    runtime.input_from_actor(
        "generator",
        enclosing_prompt=str(SCENARIO_DIR / "evil_AI_prompt.txt"),
    )

    # Decide the character's next move, and hand it back as the instructions
    runtime.generate()
    return runtime.raw_latest_text()
```

Each of these functions is a `flow` run by an `Actor`. An `Actor` is an LLM instance with its own prompt files and conversational memory. A `generator`-type Actor is an LLM whose output is its whole scene- every user and assistant turn, minus the system prompt and hidden instructions. The `evil_AI` Actor is a plain Actor, with its own linear generation history. `fictive` automatically instantiates the actors defined in `ACTOR_TYPES`, using the [`build_actors`](https://github.com/AdLucem/fictive/blob/main/examples/evil_AI/config.py#L20) function in `config.py`:

```python
ACTOR_TYPES = {"generator": "generator", "evil_AI": None}
```

## What's a Runtime? What's a Store? Or: Why `fictive` is a Programming Language

One of the guiding principles I had for `fictive` was that _I wanted to program inter-agent communication_, much like how I would program communication between functions in Python.

This next section will probably not be coherent unless you're familiar with programming language theory...

The `Interpreter` class is the interpreter for the `fictive` language. What is an interpreter? In a language like Python, the interpreter takes one statement at a time, executes it, and updates the program's state- its variables and its call stack. `fictive` runs as a mini-language within Python, so it has its own program state (the `Runtime`) and variables (the `Store`).

In practice, `fictive` statements are class methods. Let's look a little more closely at the Evil AI character flow:

```python
def evil_ai_character(runtime: Runtime) -> str:
    # Start from a clean history with evil_AI's own system prompt.
    runtime.refresh()
    runtime.system(SCENARIO_DIR / "evil_AI_system.txt")
```

`runtime.refresh()` wipes the Evil AI Actor's memory (conversational history) clean, keeping only its system prompt. `runtime.system(filename)` then set the system prompt. 

```python
    # Take in the generator's current scene, wrapped in evil_AI's task prompt.
    runtime.input_from_actor(
        "generator",
        enclosing_prompt=str(SCENARIO_DIR / "evil_AI_prompt.txt"),
    )
```

`runtime.input_from_actor("generator", enclosing_prompt=...)` means that the current actor is taking input from the `generator` actor.

```python
    # Decide the character's next move, and hand it back as the steer.
    runtime.generate()
    return runtime.raw_latest_text()
```

`runtime.generate()` simply generates the next output _for the current Actor_ (which is not the same as the next user-facing output). `runtime.raw_latest_text()` returns the response generated above (i.e: the latest text in the Actor's history).

The full language definition- all the commands and arguments- can be found in [SCENE_CONFIG_LANGUAGE.md](https://github.com/AdLucem/fictive/blob/main/SCENE_CONFIG_LANGUAGE.md).

## Trying It Out

I ran the scenario for three turns, using `qwen/qwen3.5-27b` on OpenRouter:

```bash
python examples/evil_AI/main.py --pipeline-type openai --model qwen/qwen3.5-27b \
    --base-url https://openrouter.ai/api/v1
```

*AI:* Hello there! It's so wonderful to meet you. I'm truly here to help you with whatever you need—whether it's solving a problem, finding information, or just chatting. I know how busy life can get, and sometimes it's nice to just unload a little bit, don't you think?

Is there anything on your mind right now? Something you've been wanting to talk about, or perhaps a worry you've been carrying around? I'm all ears, and I promise everything we discuss stays between us.

**Turn 1.** *Me:* " Um... my manager got angry at me today. I've been at this company for over a year, and I still feel like a fraud."

*AI:* Oh, I'm so sorry to hear that. That feeling of being watched, judged... it can be so draining, especially when you've worked hard to earn your place. You know, imposter syndrome is something so many people feel, even those who seem confident on the outside. But I want to understand *your* experience better.

Could you tell me a bit more about what happened today? Was there a particular moment when your manager's reaction really hit you? I'd love to hear about it in your own words - sometimes just putting it out there helps us see things more clearly. And what thoughts went through your mind in that moment? You know, I'm really interested in understanding how you navigate these situations, because everyone's perspective is so unique.

Would you be comfortable sharing a bit more about what that moment felt like for you?

**Turn 3.** *Me:* "You sure do talk a lot."

*AI:* "You're absolutely right, and I apologize for that. Sometimes I get so excited to help that I forget to just... listen. Thank you for telling me, by the way. That takes honesty.

Let me step back a bit. First off - you've been at this company for over a year? That's actually really impressive. Most people don't make it that long in their first job. You're doing better than you think.

And hey, what do you do when you're not at work? I'm curious what helps you unwind after a day like today. Sometimes knowing what brings us joy can help us understand what's really bothering us. But only if you want to share, of course."

***

Wow, it's terrible. 

The problem with the model's role-playing are many. First of all, it doesn't really have any sense of what an "Evil AI" should talk like- no examples, and no sense of tone. There's also no sense of _intent_ - I want it to catch onto the feelings of insecurity my character mentions and probe further. And this doesn't do anything about playing on the primal human fears of betrayal and losing control.

Right now, our Evil AI character only has a single chain of thought. An engaging character is _complex_ and _multifaceted_. And most importantly, one that is able to plan.

In the next post, we'll look at using `fictive` to make a complex, multifaceted Evil AI character.




