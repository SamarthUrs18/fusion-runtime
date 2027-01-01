<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/SamarthUrs18/fusion-runtime/main/docs/brand/logo-dark.png">
    <img alt="fusion-runtime" src="https://raw.githubusercontent.com/SamarthUrs18/fusion-runtime/main/docs/brand/logo-light.png" width="340">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/SamarthUrs18/fusion-runtime"><img alt="GitHub stars" src="https://img.shields.io/github/stars/SamarthUrs18/fusion-runtime?style=social&cacheSeconds=3600"></a>
  <a href="https://pypi.org/project/fusion-runtime/"><img alt="PyPI" src="https://img.shields.io/pypi/v/fusion-runtime?cacheSeconds=3600"></a>
  <a href="https://fusion-runtime.dev/docs"><img alt="Docs" src="https://img.shields.io/badge/docs-fusion--runtime.dev-d9612f"></a>
  <img alt="Python 3.11 to 3.13" src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue">
</p>

**A self-hosted voice agent runtime.** Speech-to-text, the LLM and text-to-speech run together on
one machine and stream into each other, so a reply starts playing while it's still being generated.

**On an RTX 4090 with a 7B model on vLLM: about 320 ms of processing once a turn ends**, or
about 870 ms from your last syllable to the first audio of the reply — the difference is a
silence wait you can configure. Medians of 31 turns on real calls, tool lookups included.
Interruptions are honoured mid-sentence.

**Bring your own agent.** Already have one, in LangGraph or your own code? `Agent(brain=graph)` lets it
answer calls, and it keeps its own model, memory and tools. Building an app instead?
`fusion-runtime-core` is the voice engine alone: voice detection, turn taking and interruptions, with
numpy and onnxruntime only.
[An agent you already have →](#an-agent-you-already-have) ·
[The voice engine →](#just-the-voice-engine-fusion-runtime-core)

**Answers real phone calls.** Point your own Twilio number at it (Exotel and Plivo too), and the
agent answers on your GPU. Tested on real Twilio calls: the caller asks about an order, the agent
looks it up and changes the delivery with tools mid-call, and the caller can cut in. Asked for a
person, it puts them through, and takes a message if nobody answers.
[Phone calls →](#phone-calls)

**Sixteen callers on one GPU.** On an RTX 4090 with a 7B model on vLLM, eight callers hear a reply
about 1.4 s after their question ends and sixteen about 2 s, with every turn answered. Whisper takes
several callers in one pass, Kokoro speaks several sentences at once, and speech can come from any
OpenAI-compatible server instead.
[Several callers at once →](#several-callers-at-once)

## Quickstart

Requires Python 3.11–3.13.

```bash
pip install fusion-runtime
```

The first install can sit quiet for a few minutes: where there's no ready-made llama.cpp for your
machine, pip builds it. That's normal.

**On an NVIDIA GPU** (Linux), install the `cuda` extra too. It brings the CUDA 12.8 libraries
Whisper and Kokoro run on (cuBLAS, cuDNN, cuFFT, cuRAND) and onnxruntime's GPU build. fusion
also asks for the CPU build, and the two share one folder, so keep only the GPU one (else Kokoro
can quietly run on the CPU). Then put the libraries first on the library path:

```bash
pip install "fusion-runtime[cuda]"
pip uninstall -y onnxruntime && pip install --force-reinstall --no-deps "onnxruntime-gpu>=1.18,<1.27"
export LD_LIBRARY_PATH="$(python -c "import glob, os, site; print(':'.join(sorted(glob.glob(os.path.join(site.getsitepackages()[0], 'nvidia', '*', 'lib')))))")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
frun doctor      # checks the libraries load and Kokoro opens on the GPU
```

The GPU Docker image and `scripts/pod_start.sh` do both for you.

An agent is one file. This is the whole thing:

```python
# agent.py
from fusion_runtime import Agent, LLM, STT, TTS, Turns

agent = Agent(
    name="shopkart-orders",
    prompt="You are the order line for ShopKart. Keep answers to one short sentence.",
    greeting="Hi, this is ShopKart. How can I help with your order?",   # said as soon as a caller connects
    stt=STT("whisper-tiny.en"),          # or "whisper-small" for better accuracy
    llm=LLM("qwen2.5-0.5b-q4", max_tokens=256),
    tts=TTS("kokoro-v1.0", voice="af_heart"),
    turns=Turns(wait_ms=500, interrupt_after_ms=300),
)
```

```bash
frun models pull agent.py     # exactly the models it names, nothing else
frun up agent.py              # add --reload to restart on every edit
```

Then talk to it from a second terminal:

```bash
pip install "fusion-runtime[talk]"
frun talk
```

That is the whole loop — one file, two commands, a conversation. Talk over the agent to
interrupt it.

`frun up` with no file runs a default agent if you just want to hear it work, and `frun doctor`
checks libraries, GPU, models and audio and says how to fix what it finds.

### In a browser instead

The runtime serves a browser client at **http://localhost:8000** — the same one you would embed
in your own page.

With no keys configured, open it and click Talk. With keys configured (`FUSION_ACCEPTED_KEYS`),
a page can't hold a secret, so it needs a short-lived session token:

```bash
frun token        # prints a URL with a token in it — open that
```

Tokens are single-use and expire in about a minute. The page is handed its next one over the
socket it already has, so a conversation keeps going without asking again. If you open the bare
URL on a server with keys, the connection closes and the page says the token wasn't accepted.

### Naming models

A model is a catalog id (`frun models list`), a file path, `hf:owner/repo` for anything on
Hugging Face, or a URL for an OpenAI-compatible endpoint — for speech too, not only the LLM:

```python
stt=STT("http://gpu-box:8003/v1", model_name="openai/whisper-large-v3-turbo"),   # vLLM serving Whisper
tts=TTS("https://api.openai.com/v1", model_name="gpt-4o-mini-tts", voice="alloy",
        api_key_env="OPENAI_API_KEY"),                                          # or a hosted voice
```

Speech to text goes to `/audio/transcriptions`, text to speech to `/audio/speech` (asked for as raw
PCM and played as it arrives). A model on vLLM, SGLang or
llama-server is named with that server in front — `vllm:hf:Qwen/Qwen2.5-7B-Instruct-AWQ` — and
found at the server's usual address (`url=` for another). `frun up` starts vLLM and SGLang itself.

**Deepgram, ElevenLabs and Sarvam** have APIs of their own, and are named with the service in front:

```python
stt=STT("deepgram:nova-3", language="en", keyterm=["Acme"]),                    # key: DEEPGRAM_API_KEY
tts=TTS("elevenlabs:eleven_flash_v2_5", voice="<voice id>", stability=0.4),     # ELEVENLABS_API_KEY
```

```python
stt=STT("sarvam:saaras:v4", language="hi"),                                     # Indian languages, both ways
tts=TTS("sarvam:bulbul:v4-flash", language="hi", speaker="shubh_enhi_ads"),     # SARVAM_API_KEY
```

Put the key in `.env`. The services' own setting names work (`voice_id`, `speaker`, `pace`,
`language_code`). Deepgram and Sarvam listen over one live connection per call, so the words arrive
while the caller talks and each second of speech is sent, and paid for, once; silence isn't sent. If
the connection drops mid-sentence, fusion reconnects and sends that turn again. With a service, the
call leaves your server: see [What leaves your server](#what-leaves-your-server). These adapters
follow the services' documentation. ElevenLabs and Sarvam are tested with the real services, Deepgram
against a stand-in so far, and none of them on a phone line yet.

Settings are checked against the runtime that runs the model, so a misspelt one fails at startup
with the name it probably meant instead of being ignored. For llama.cpp that includes
`flash_attn`, `kv_cache_type="q8_0"` (half the context memory), `use_mlock`, `main_gpu` and
`llama_kwargs` for anything else; for an endpoint, `extra_body` for server-specific sampling
(`None` leaves one of fusion's own settings out). A model that refuses `max_tokens` or `temperature`,
as OpenAI's reasoning models do, is asked again without it. Those think before they speak: ask for
little of it, `extra_body={"reasoning_effort": "low"}`, or the caller waits.

Secrets never go in the agent file — it names the *variable* holding a key
(`api_key_env="GROQ_API_KEY"`), so `agent.py` is safe to commit.

### Tools

A tool is a function. The model reads its name, docstring and type hints, calls it when it needs
to, and answers with what it returned:

```python
from fusion_runtime import Agent, LLM, tool

@tool
async def order_status(order_id: str) -> dict:
    """Look up where an order is and when it will arrive.

    Args:
        order_id: The order number, as the caller reads it out.
    """
    return await orders.lookup(order_id)

agent = Agent(prompt="...", llm=LLM("vllm:hf:Qwen/Qwen2.5-7B-Instruct-AWQ"), tools=[order_status])
```

What the model says before calling ("Let me check.") is spoken while the tool runs. Each call has
a timeout (`@tool(timeout_s=...)`, 10 s by default); ordinary functions run on a worker thread;
a tool that fails tells the model what went wrong rather than ending the call; and talking over
the wait cancels it. After `max_tool_rounds` calls in one turn (4) the model has to answer.

Smaller models sometimes say "Let me check" and end the reply without calling the tool, and the
caller hears silence until they speak. One sentence in the prompt stopped it for Qwen 7B on turns
from real calls (from 1–3 in 20 to 20 in 20): *"Never say you are checking or looking something up
without calling the tool in that same reply: call it, then answer with what it returns."*

Or they write a call nobody can read, which the server leaves out: the same silence. On vLLM fusion
notices that more was written than was sent, and asks for the call again (`llm.tool_call_recovered`).
And now and then a small model changes something nobody asked for. In the description of a tool that
changes things, say when it may be used: *"Only when the caller has asked for it to be moved, and said
when."*

Tools need an LLM server that can call them — vLLM or SGLang (`frun up` starts them with tool
calling on), llama-server (`--jinja`) or a hosted API. The in-process
llama.cpp runtime can't, and `frun up` says so at startup. A runnable version is
[`examples/tools_agent.py`](https://github.com/SamarthUrs18/fusion-runtime/blob/main/examples/tools_agent.py).

### Who is calling, and hanging up

A tool that needs to know who is calling takes a parameter typed `Call`. fusion fills it in, and
the model never sees it. `hang_up` is a ready-made tool that lets the model end the call:

```python
from fusion_runtime import Agent, Call, hang_up, tool

@tool
async def my_orders(call: Call) -> list:
    """Look up the caller's recent orders."""
    return await shop.orders(phone=call.caller)      # None if the number is withheld, or in a browser

agent = Agent(
    prompt="... When the caller says goodbye, call hang_up.",
    tools=[my_orders, hang_up],
)
```

- **`call.caller` and `call.called`** are the two phone numbers, as the provider writes them, and
  `call.via` is `twilio`, `exotel`, `plivo` or `websocket`. A caller's number can be faked: use it to
  find an order, not to prove who someone is. It isn't logged, unless you log content.
- **`call.info`** is a dict for anything you want to remember during the call. It starts with the call's
  own [variables](#names-dates-and-other-variables), if it has any.
- **`call.end()`** ends the call from a tool of your own, once its result has been said.
- **The goodbye is heard first.** The call closes after the agent's last words have played. If the
  caller talks over them, or starts to speak as they end, they have more to say, and the call goes on.
  A cough or a noise doesn't keep it open.
- **Try it with your model.** Whether it hangs up at the right moment is the model's decision, and
  very small ones may never do it (Qwen 0.5B never did in our test). Otherwise the call ends when the
  caller hangs up, or after 60 s without speech (`FUSION_MAX_SILENCE_S`).

On Twilio and Plivo, the call is over when fusion closes it. On Exotel, the call flow moves on to the
applet after Voicebot, so make that one a hang-up. A [company of your own](#a-phone-company-fusion-doesnt-know)
does whatever its reply says comes after the stream.

### Names, dates and other variables

`{{name}}` in the greeting or the prompt is filled in for each call:

```python
agent = Agent(
    greeting="Hi {{name}}, this is ShopKart. How can I help?",
    prompt="""You are the order line for ShopKart. It is {{time}} on {{date}}.
The caller's name is {{name}} ("there" means you don't know it).""",
    variables={"name": "there"},        # what a call without its own says: "Hi there"
    timezone="Asia/Kolkata",            # whose date and time; a rented server's own is usually UTC
)
```

- **`{{date}}` and `{{time}}`** are always there: when the call started, as "Monday, 28 December 2026"
  and "2:05 PM". Without them a model doesn't know what "next Tuesday" is.
- **Any other name is yours**, and needs a default. An agent that uses one without it doesn't start,
  so a caller never hears the braces.
- **A call brings its own** with a session token: your backend asks for the token, says who it's for,
  and gives the page the link as usual.

  ```bash
  curl -X POST https://<server>/v1/sessions -H "Authorization: Bearer $FUSION_API_KEY" \
       -H "Content-Type: application/json" -d '{"variables": {"name": "Asha", "order_id": 1042}}'
  ```

  Tools and brains read the same values as `call.info["order_id"]`. A page can't set them itself.
- **For a phone call your code places** on Twilio, Plivo or a [company of your own](#a-phone-company-fusion-doesnt-know), add the token to the address the provider
  asks for instructions: `https://<server>/v1/phone/twilio?token=...`. The values stay on your server;
  the provider sees only the token. It must outlast the ringing: `"expires_in": 300`. fusion doesn't
  place calls itself, and Exotel calls get the defaults.
- **Try it:** `frun talk --var name=Asha`, or `frun token --var name=Asha` for a link.

Sentences without variables are still made at start-up; one with a caller's name is made as the call
begins, so it starts a little later. Values are never logged, only their names. They go into the
model's instructions, so treat something a stranger typed into a form with care: a tool that changes
things should check with your system, not with the prompt.

### When a reply fails

A model can be down, or refuse a request because you're over its limit. The caller then hears nothing,
and silence sounds like a dead line. One line gives the agent something to say:

```python
agent = Agent(
    prompt="...",
    if_reply_fails="Sorry, I didn't catch that. Could you say it again?",
)
```

- **The caller says it again**, and the model is asked again. This covers a failed LLM, speech-to-text
  or text-to-speech request.
- **It's made when the server starts**, so it can be said even when the voice service is what's down. It
  can't use `{{variables}}`.
- **After three failures in a row the call ends**, as it does without this line, but the caller is told
  first: "I'm sorry, something isn't working right now. Please try again later."
  `if_replies_keep_failing="..."` changes those words, for example for another language.
- **If the agent had already said goodbye**, the call ends instead.

Without the line nothing is said, as before. Failures are logged either way (`turn.failed`).

### Passing a call to a person

```python
from fusion_runtime import transfer_to

tools=[transfer_to("+15550100200", when="the caller asks for a person, or is upset")]
```

The agent says it's connecting them, and Twilio rings that number. You set the number; the model only
decides when, and never sees it. If nobody picks up within 25 s (`ring_s=`), the caller is back with
the agent, which remembers the call and offers to take a message (`if_no_answer=` changes the words).
For several people, name them: `transfer_to("+1...", to="billing", when="...")`. From a tool of your
own, or an agent you already have, it's `call.transfer("+15550100200")`.

- **Twilio calls only, for now.** On other lines the agent says it can't, and offers to take a
  message. `call.can_transfer` tells your code.
- **Voicemail counts as an answer**, so ring a desk or a call group rather than a mobile that has it.
- **The person hears the caller only**, with no summary of the call first.
- **You pay Twilio for the second leg**, from fusion's side of the call until the two hang up.
- **Several fusion servers behind one number** must get all of a call's requests on the same server.

After nobody answers, asking for a person again rings only if the caller insists: first they're asked
for their message. Talking over "I'm connecting you" takes the transfer back, as it does a goodbye.

Tested on real Twilio calls to a phone in India (1 January 2027), answered and not.

### Answering from your own documents

Retrieval is a tool like any other: a function that takes the caller's question and returns a few
short passages, which the model answers from.

```python
@tool(timeout_s=3)
def search_help(question: str) -> dict:
    """Search the shop's help articles: returns, refunds, delivery, cancelling orders.

    Args:
        question: What the caller wants to know, in their words.
    """
    return {"passages": my_search(question, limit=3)}
```

`my_search` is yours: a vector database, Elasticsearch, your help centre's API.
[`examples/knowledge_agent.py`](https://github.com/SamarthUrs18/fusion-runtime/blob/main/examples/knowledge_agent.py) is a runnable version with a small
keyword search over the Markdown files in [`examples/knowledge/`](https://github.com/SamarthUrs18/fusion-runtime/tree/main/examples/knowledge/), in plain
Python with nothing to install.

On a call, two things matter more than in a chat window. A lookup costs a second model round
before the caller hears anything, so if your knowledge fits in a page or two, put it in the prompt
instead: that's faster than any search. And passages go into the prompt, so keep them short (a few
sentences each, a few per search): long ones slow the model's first word.

### An agent you already have

If you've built an agent already (LangGraph, or your own code), it can answer instead of a prompt
and a model. Keep it as it is, and give it to the agent file as `brain=`:

```python
from fusion_runtime import Agent, STT, TTS
from my_agent import graph            # your LangGraph agent, unchanged

agent = Agent(
    brain=graph,
    greeting="Hi, this is ShopKart. Which order can I help you with?",
    stt=STT("whisper-tiny.en"),
    tts=TTS("kokoro-v1.0", voice="af_heart"),
)
```

`frun up`, `frun talk`, the browser page and phone calls all work as before. The agent keeps its
own model, tools and memory; fusion speaks the words of its reply as they stream (not tool calls
or results), and stops it when the caller talks over it.

A graph with a checkpointer keeps one thread per call (the call's session id). A voice call can
undo a turn in ways a chat can't: the caller talked over the reply, cut in while a tool was still
running, or paused and carried on. When that happens, the turn is rebuilt from the checkpoint
before it with what was really said, so the agent doesn't go on as if the caller heard words they
didn't. A tool that ran during a rebuilt turn is gone from the graph's memory, so make tools that
change things safe to run twice. `LangGraphBrain(graph, nodes=["agent"])` speaks only the nodes
named, for a graph whose router or grader is also a model.

A graph that stops to ask, with `interrupt("Cancel order 104, are you sure?")`, has its question
spoken, and `interrupt()` returns the caller's answer as text. That needs a checkpointer.

Whether the agent uses its tools is up to its model, and very small ones often don't: in our tests
Qwen 2.5 0.5B answered without looking anything up. Use a model known for tool calling.

A function works too: `async def brain(messages)` that yields the reply's text. It gets the
conversation as fusion keeps it (only what the caller heard; `messages[i].cut_off` marks a reply
they talked over). A runnable version is
[`examples/langgraph_agent.py`](https://github.com/SamarthUrs18/fusion-runtime/blob/main/examples/langgraph_agent.py).

The agent gets the call too: `turn.call` in a function that takes `turn`
(`async def agent(messages, turn)`), or `current_call()` in anything it runs, such as a LangGraph tool.
`call.caller` is who is calling, and `call.end()` hangs up after this reply
([more](#who-is-calling-and-hanging-up)).

## On your own site

```html
<script src="https://your-server/fusion-runtime.js"></script>
<button id="talk"></button>
<script>FusionRuntime.attach({ button: "#talk" });</script>
```

The runtime serves the browser client it uses itself, so the page you demo with is the one your
site embeds. With no `url` it connects back to wherever the script came from.

Browsers only allow a microphone on `https://`, so a deployment needs TLS and `wss://`. A page
never holds an API key: your backend mints it a short-lived token.

## Phone calls

**Tested on real Twilio calls** to a US number, from a mobile in India and from a second Twilio
number: the agent looked orders up and changed deliveries with tools mid-call, and the caller
talked over it and it stopped. On an RTX 4090 (19 November 2026) the agent started answering
400–630 ms after the caller stopped, every cut-in stopped it, and the short words people cut in
with ("No, it's 1043", "OK", "Wait") reached the transcript whole. Exotel and Plivo are built from the providers' documentation and
tested with the [simulator](https://github.com/SamarthUrs18/fusion-runtime/blob/main/tools/phone_sim/README.md), not yet on real numbers; if your account
behaves differently, open an issue.

Keep your own number and your provider account (and its KYC); the provider streams each call to
fusion, and the agent answers it. Twilio, Exotel and Plivo:

| Provider | Point the number at | Set where fusion runs |
|---|---|---|
| Twilio | voice webhook "A call comes in": `https://<server>/v1/phone/twilio` (POST) | `FUSION_TWILIO_AUTH_TOKEN`: the account's auth token |
| Exotel | a Voicebot applet in the call flow: `wss://fusion:<key>@<server>/v1/phone/exotel/stream?sample-rate=16000` | `FUSION_ACCEPTED_KEYS`, with the key in that URL |
| Plivo | the number's answer URL: `https://<server>/v1/phone/plivo` (POST) | `FUSION_PLIVO_AUTH_TOKEN`: the account's auth token |

Using another company? [Add it yourself](#a-phone-company-fusion-doesnt-know), from a file next to your agent.

Each request is checked before a call is taken: Twilio's webhook signature, the key in Exotel's
URL, Plivo's signature on the stream. Behind a proxy, set `FUSION_PUBLIC_URL` to the address the
provider calls (on a Runpod pod `frun up` sets it), since that's the address they sign.

A call gets everything a browser conversation does: the same limits, interruption (the provider
drops the agent's unplayed audio the moment the caller talks over it), tools and logs, with
`transport=twilio` and the call's id on `session.start`. On top of that:

- The greeting is made when the server starts, so a caller hears it within ~50 ms.
- A full server answers "all our lines are busy" rather than dropping the call.
- A dead line is faint hiss, not silence: nothing from the caller above `FUSION_PHONE_FLOOR_RMS`
  (40) for `FUSION_DEAD_LINE_S` (10 s) is logged as a quiet line, and every call's `session.end`
  records its loudest moment and whether the caller was heard at all.

Try it without a number or an account: [`tools/phone_sim`](https://github.com/SamarthUrs18/fusion-runtime/blob/main/tools/phone_sim/README.md) plays the
provider's side from your machine, with your microphone, at phone quality.

On Twilio, test by calling a number of your own. The console's test call on a trial account comes
from a shared sandbox number that neither signed its requests nor streamed the call's audio to
fusion in our tests, and a newly upgraded account may hold calls until Twilio's KYC (a Trust Hub
customer profile) is approved. A refused webhook is logged with the address fusion checked, which
tells a wrong address from a wrong token.

Calls that cross a border can lose audio on the way, before it reaches fusion: in our tests calls
between India and a US number dropped parts of words, and calls Twilio placed to India reported
"answered" while the phone was still ringing, then stayed silent. Test with a caller in the
number's own country, or call it from a second number with Twilio's
[Dev Phone](https://www.twilio.com/docs/labs/dev-phone).

Phone audio is narrower than a microphone's, and Whisper small mishears more on it: "order 1042"
came through as "RDEF 1042" for one caller. For callers, a larger model and a longer pause help,
for about half a second more before each reply: `stt=STT("hf:deepdml/faster-whisper-large-v3-turbo-ct2")`
(`frun models pull` it first) and `turns=Turns(wait_ms=800)`, so a caller who pauses mid-sentence
isn't answered halfway. On a GPU with several callers, the same large model served by vLLM is
faster still: see [Several callers at once](#several-callers-at-once).

A caller's first sound is soft, and the voice detector is only sure a frame or two into a word, so
the 256 ms before speech is sent along with it: a quick "No" or "Wait" said over the agent isn't
clipped to "o" or "ait". `vad=VAD(pre_roll_ms=...)` changes it.

A sound too short to be words isn't answered: a click, a cough, or the line connecting. Whisper
still writes words for those ("Thank you." for a 160 ms sound as a phone call connected), so a turn
with less than 250 ms of speech in it is dropped and logged as `turn.too_short`. Short real words
are longer: a caller's "Okay" measured 480 ms. `vad=VAD(min_speech_ms=...)` changes it, and 0 turns
it off.

### A phone company fusion doesn't know

Any company that streams a call's audio over a WebSocket, as JSON messages, can be added from a file
next to your agent. fusion itself doesn't change:

```python
from vobiz import Vobiz          # vobiz.py, in the same folder

agent = Agent(prompt="...", phone=[Vobiz()])
```

That file says how the company's requests and messages look:

```python
class Vobiz(PhoneProvider):      # from fusion_runtime import PhoneCall, PhoneProvider
    name = "vobiz"               # its webhook is https://<server>/v1/phone/vobiz

    def check(self, request): ...               # is this really from them? Compare their signature
    def ringing(self, request): ...             # which call: PhoneCall(id=..., caller=..., called=...)
    def answer(self, request, stream_url): ...  # the reply that streams the call to stream_url

    def started(self, message): ...             # the stream's first message, as a PhoneCall
    def heard(self, message): ...               # ("audio", base64), ("played", name), ("key", "5") or None
    def play(self, audio, call): ...            # their message to play audio to the caller,
    def mark(self, name, call): ...             # to say when it has been played,
    def clear(self, call): ...                  # and to drop the rest when the caller interrupts
```

fusion does the rest: converting the audio, interruption, limits, logs, `call.caller`, variables and
hanging up. [`examples/vobiz_phone`](https://github.com/SamarthUrs18/fusion-runtime/tree/main/examples/vobiz_phone)
is a whole one, for Vobiz in India: written from their documentation and tested with the simulator,
not yet on a real number.

- **Nobody gets in without a check.** `check` says no until you write one. After it passes, the
  address in `stream_url` carries a single-use token, so give the company all of it. A company that
  can't sign its requests can send one of fusion's keys instead (Basic or Bearer).
- **Audio** is 8 kHz μ-law unless you set `audio = "pcm16"` and `rate` (8000, 16000 or 24000).
- **Mistakes show when the agent starts**, where they can: a missing method, or a message that isn't
  JSON. One during a call is logged as `phone.provider_failed`.
- **Not covered:** SIP, companies that send raw audio instead of JSON, and passing a call to a person.

### Numbers read out in pieces

People read out phone and order numbers a few digits at a time, with a pause between pieces. So
when the words so far end in a number, the agent waits 1 s instead of half a second before
answering (or your `wait_ms`, if that's longer). If the caller carries on within 1.5 s of that, while
the agent has started answering, the two parts still become one turn: that's decided on the caller's own pause, so a number read out as
"one zero … four three" reaches your agent as "1-0. 4, 3." in one message.

On a call, people often wait for an "mm-hm" after each piece before going on. The agent can do that:

```python
from fusion_runtime import NumbersReadOut, Turns

turns=Turns(wait_rules=[NumbersReadOut(acknowledge="Mm-hm.")])   # "Mm-hm." after each piece
turns=Turns(wait_rules=[NumbersReadOut(acknowledge="repeat")])   # or read it back: "9, 8, 4, 5."
```

The acknowledgement is said while the caller's turn stays open, after they pause 600 ms on a piece
of 3 or more digits. It isn't a reply: your agent isn't asked, it isn't kept in the conversation,
and talking over it is the caller carrying on. When they stop, the agent answers 2 s after the last
acknowledgement finished playing, with the whole number in one message. That makes the reply about
2 s slower than usual, which is why it's off unless you turn it on. Each setting is an argument:
`NumbersReadOut(wait_ms=1000, acknowledge=None, acknowledge_after_ms=600, then_wait_ms=2000, min_digits=3)`.

`NumbersReadOut` is one wait rule, and you can write your own: a class with a `wait()` method
that looks at the words so far and returns how long to wait, and what to say meanwhile if anything.

```python
from fusion_runtime import NumbersReadOut, Turns, Wait, WaitRule

class SpellingOut(WaitRule):
    """A name or code spelled letter by letter: "S, A, M ..." """
    name = "spelling"

    def wait(self, transcript, *, acknowledged="", language=None):
        last = transcript.rstrip(" .,").rsplit(" ", 1)[-1]
        return Wait(1200) if len(last) == 1 and last.isalpha() else None  # None: no opinion

turns=Turns(wait_rules=[NumbersReadOut(), SpellingOut()])
```

`wait_rules` replaces the defaults, so keep `NumbersReadOut()` in the list if you want it, and pass
`[]` for none. When more than one rule answers, the longest wait wins (never less than `wait_ms`), and
a turn detector's answer comes first. Rules are shared by every call, so they keep no state of their
own. A rule that raises an error, or answers something that isn't a wait, is logged (`turn.wait_rule_failed`) and skipped. Every turn's `turn.end_detected` says
which rule set its wait, and `turn.acknowledged` is logged for each acknowledgement.

**Slow speech models.** While someone talks, their words so far are transcribed every second. A model
that needs longer than that (a bigger Whisper on a laptop's CPU) is asked less often, so it doesn't fall
behind: it spends at most half the time on it. When they pause, whatever isn't transcribed yet always is,
so no words are lost. Change the pace, or write your own:

```python
from fusion_runtime import SteadyPace, TranscribePace, Turns

turns=Turns(transcribe_pace=SteadyPace(every_s=0.5))      # live text sooner, for a fast model

class AtPauses(TranscribePace):
    """Only when the caller pauses: for a slow model, when nothing reads the words live."""
    name = "at-pauses"

    def next_after(self, *, took_s, turn_s):   # how long the last pass took, speech so far
        return None                            # or seconds of new speech until the next pass

turns=Turns(transcribe_pace=AtPauses())
```

## Authentication

```bash
frun key new
FUSION_ACCEPTED_KEYS=web:frun_kR7m...
```

Without keys the server answers on `localhost` only, and `frun up --host 0.0.0.0` refuses to
start. `frun talk`, a backend or curl send the key in an `Authorization` header; a browser page
gets a short-lived, single-use token from `POST /v1/sessions` instead, because a page can hold
neither a secret nor a header.

`frun token` prints a link with such a token in it. It has to be opened within a minute;
`frun token --expires-in 600` gives it ten (up to an hour), and it still works only once.

Concurrency caps, message and audio limits, idle timeouts, origin allowlists and proxy trust all
have working defaults — see the docs.

## What leaves your server

With models on your own machine, nothing of a call does. A model you name by URL or by service gets its
part of every call: speech-to-text the caller's voice, the LLM the conversation, text-to-speech the
agent's words. `frun up` says who gets what as it starts. Check what each keeps:
`STT("deepgram:nova-3", mip_opt_out=True)` keeps your audio out of Deepgram's model training.

onnxruntime, which runs Kokoro and voice detection, has Microsoft usage telemetry built in; fusion
turns it off. To turn it back on, set `ORT_DISABLE_TELEMETRY=0` before starting fusion. If your own
code imports onnxruntime before fusion, set `ORT_DISABLE_TELEMETRY=1` yourself: onnxruntime reads
it only once, when it's imported (fusion warns when this happens).

## Performance

On an RTX 4090 (December 2026): Qwen2.5-7B-Instruct-AWQ on vLLM, with Whisper small and Kokoro on
the same card. Three real calls, one in the browser and two on Twilio, order lookups included: 31
times the caller finished and the agent answered.

| | Median | Range |
|---|---|---|
| **The agent's work:** from deciding you've finished to the reply starting | **321 ms** | 165–538 ms |
| **What you hear:** from your last word to the reply starting | **872 ms** | 681–1081 ms |
| ↳ of which: the pause fusion waits through to be sure you've stopped | ~500 ms | `turns.wait_ms` |

**Two numbers, because there are two honest answers.** The pause is what stops the agent from
answering every time you take a breath mid-sentence, and a caller does hear it. Shorten it with
`Turns(wait_ms=...)`, or use a turn detection model (see [Turn detection](https://fusion-runtime.dev/docs#turn-detection)).
Quote whichever number you like, but say which one: a voice stack claiming a number under 500 ms
is almost always measuring from "we decided the caller stopped", not "the caller stopped".

Every figure is the runtime's own per-turn telemetry (`frun talk --verbose`, the browser console,
or `frun bench`), so you can measure the same on your own hardware rather than trusting ours.

## Several callers at once

Measured with `frun bench` on an RTX 4090: real WebSocket sessions, each streaming a recorded
question about an order in real time, three turns each. The time is how long a caller waits from
the end of their question to the first audio of the answer, including the pause that decides
they've finished. Median and worst turn of each round, the middle of three runs; 19 November 2026.
"Before" is speech as it ran in 0.1.4: Whisper one caller at a time, Kokoro one sentence at a time.

| Callers | Before: median | Before: worst | 0.1.5: median | 0.1.5: worst |
|---|---|---|---|---|
| 1 | 724 ms | 876 ms | **596 ms** | 760 ms |
| 4 | 1472 ms | 2278 ms | **1014 ms** | 1246 ms |
| 8 | 1938 ms | 3362 ms | **1414 ms** | 2112 ms |
| 12 | 1692 ms | 4094 ms | **1868 ms** | 2722 ms |
| 16 | 3068 ms | 7152 ms | **2264 ms** | 3277 ms |

The worst turn is where it shows: at sixteen callers it went from 6.6–8.5 s to 3.1–3.7 s. The
medians move less and are noisier (at twelve, "before" ranged 1.3–1.9 s over its three runs).
Nothing failed in either. The "before" rows for 1 and 4 callers are a single run.
Qwen2.5-7B-Instruct-AWQ on vLLM, Whisper small and Kokoro, all on the one card: the
[tools agent](https://github.com/SamarthUrs18/fusion-runtime/blob/main/examples/tools_agent.py) with its defaults.

**What changed in 0.1.5:**

- **Whisper takes callers together.** Questions that arrive while it's busy go through in one pass,
  up to 8 on a GPU (`STT(..., max_batch=N)`). A caller who finds it free goes at once, alone, so
  one caller is never slower for it. At sixteen callers, speech to text held at about 1 s instead
  of 1.5–3 s.
- **Kokoro speaks four sentences at once** on a GPU (`TTS(..., max_concurrency=N)`). With Whisper
  faster, callers had just queued for the voice instead.
- **The server stopped freezing under load.** Compressing every frame of reply audio, and setting
  up many calls at once, held up everyone's audio and interruptions for 100–400 ms at a time.
  Both are fixed, and a stall now names the code that caused it in the log (`event_loop.stall
  where=...`).

**Speech from a server of its own.** vLLM can serve Whisper too, and fusion talks to it like any
OpenAI-compatible endpoint. The same large model, Whisper large-v3-turbo, at sixteen callers:

| Whisper large-v3-turbo | 1 caller | 8 callers | 16 callers |
|---|---|---|---|
| On vLLM, `STT("http://localhost:8003/v1", model_name=...)` | 573 ms | 1405 ms | 1850 ms |
| In fusion, `STT("hf:deepdml/faster-whisper-large-v3-turbo-ct2")` | 745 ms | 1620 ms | 3174 ms |

So on a GPU with many callers, the more accurate model costs nothing if vLLM serves it. You start
that server yourself for now:

```bash
~/vllm-env/bin/pip install "vllm[audio]"
~/vllm-env/bin/vllm serve openai/whisper-large-v3-turbo --port 8003 --gpu-memory-utilization 0.12
```

**The language model was never the limit on vLLM or SGLang.** Its first token stayed under
~260 ms from one caller to sixteen. With the model in-process on llama.cpp, four callers is the
ceiling: one context decodes one reply at a time (on a 3090, twelve callers waited 4.8 s for a
first token). Earlier measurements, on an RTX 3090 in September:

| Callers | In-process llama.cpp | vLLM | SGLang |
|---|---|---|---|
| 1 | ~460 ms | 398 ms | 410 ms |
| 4 | ~740 ms | 698 ms | 848 ms |
| 8 | ~4600 ms | 1086 ms | 1054 ms |
| 12 | ~7500 ms | 1083 ms | 1264 ms |
| 16 | — | 2064 ms | 1598 ms |

These are the server's own figures, from the turn being judged over to audio coming back, without
the pause. Measured 26 September 2026:
Qwen2.5-7B-Instruct-AWQ, `--gpu-memory-utilization 0.6`, `--max-model-len 4096`, Whisper small and
Kokoro on the same card, both servers with default settings otherwise. The in-process column is
Qwen 7B q4 GGUF on llama.cpp, 21 September.

**Tools hold up under load.** On that 3090, every caller asked about the same order on every turn: vLLM looked
it up in 122 of 123 turns, SGLang in 109. On SGLang every session looked it up the first time;
the turns without a lookup were the question asked a second, third or fourth time, answered from
the lookup already in the conversation. That is correct, but if your data can change during a
call, tell the agent to look things up again.

To run the model on vLLM or SGLang, name it in the agent and `frun up` starts the server for you:

```python
llm = LLM("vllm:hf:Qwen/Qwen2.5-7B-Instruct-AWQ")     # frun up starts vLLM on :8002
llm = LLM("sglang:hf:Qwen/Qwen2.5-7B-Instruct-AWQ")   # ...or SGLang on :30000
llm = LLM("http://gpu-box:8000/v1", model_name="...")  # or any OpenAI-compatible server you run
```

Install the engine once, in its own environment (it brings its own torch and CUDA), and tell
fusion where it is:

```bash
python3 -m venv ~/vllm-env && ~/vllm-env/bin/pip install vllm
export FUSION_LLM_ENGINE_ENV=~/vllm-env
frun models pull agent.py     # the LLM too (5.6 GB here), where vLLM looks for it
frun up agent.py
```

Without the pull, vLLM downloads the model during its first start, which takes 5–15 minutes and
looks like nothing is happening.

`frun up` starts the server before loading speech, so it takes its share of the GPU first (60%
by default, which fits a 4-bit 7B model next to Whisper and Kokoro on a 24 GB card), restarts it
if it exits, and stops it with Ctrl+C. GPU memory, context length, tool parsing, extra engine
flags and logs are in [the docs](https://fusion-runtime.dev/docs#llm-servers).

## Docker

| | Image | Compose file |
|---|---|---|
| A laptop, or any machine without an NVIDIA GPU | `ghcr.io/samarthurs18/fusion-runtime:cpu` | `docker/docker-compose.yml` |
| An NVIDIA GPU server | `ghcr.io/samarthurs18/fusion-runtime:latest` | `docker/docker-compose.gpu.yml` (fusion + vLLM) |

```bash
cd docker
docker compose run --rm fusion models pull     # once
docker compose up                              # or: -f docker-compose.gpu.yml
```

On a laptop, `pip install fusion-runtime` is simpler still. Keys, models and your own agent
file are in [the docs](https://fusion-runtime.dev/docs#deploying).

## The `frun` CLI

| | |
|---|---|
| `frun up [agent.py]` | Starts the server, and vLLM or SGLang if the agent names one. `--host`, `--port`, `--reload`, `--llm-log` |
| `frun talk` | Talks to it from a terminal, with a latency summary per turn. `--var name=Asha` fills in a variable |
| `frun bench` | Several callers at once against a running server, and which stage they wait on |
| `frun models list` / `pull` | What's available, and downloading it |
| `frun key new` / `keys list` / `token` | Keys and browser tokens |
| `frun doctor` | Checks the machine and says how to fix what's wrong |
| `frun version` | The installed version. `--version` and `-V` work too |

`fusion-runtime` works as an alias for `frun`.

## Using it as a library

`frun up agent.py` covers running an agent. The pipeline can also run inside your own process —
for a queue worker, a test, or a batch job over recorded calls — with no server involved. See
[`examples/sdk_example.py`](https://github.com/SamarthUrs18/fusion-runtime/blob/main/examples/sdk_example.py), which is runnable, and
[the docs](https://fusion-runtime.dev/docs#python).

### Just the voice engine: `fusion-runtime-core`

Already have an agent or an app, and want it to talk? `fusion-runtime-core` is the voice engine
alone, with no server: it hears when the user has finished, speaks your agent's reply as it
streams, and stops the moment they talk over it.

```bash
pip install "fusion-runtime-core[speech,audio]"
```

```python
from openai import AsyncOpenAI
from fusion_runtime_core import Voice

llm = AsyncOpenAI(base_url="http://localhost:11434/v1", api_key="unused")   # any OpenAI-compatible API

async def brain(messages):           # the conversation in, your LLM's reply out
    reply = await llm.chat.completions.create(
        model="llama3.1:8b", stream=True,
        messages=[{"role": m.role, "content": m.content} for m in messages])
    async for chunk in reply:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content   # spoken a sentence at a time, as it arrives

voice = Voice(brain=brain, stt="whisper-tiny.en", tts="kokoro-v1.0",
              greeting="Hi, how can I help?")
voice.talk()                         # this machine's mic and speakers, until Ctrl+C
```

The brain can just as well call an agent of your own: whatever it yields is spoken. A compiled
LangGraph graph needs no function at all: `Voice(brain=graph, ...)`. `talk()` removes the agent's
own voice from the microphone, so speakers work as well as headphones. In an app with its own
audio, use `run()`:

```python
voice.on("interrupted", speaker.flush)             # they talked over the agent: stop playing, now

async for audio in voice.run(mic_chunks(), playing=speaker.is_playing):
    speaker.play(audio)                            # 16-bit mono PCM at voice.output_rate
```

`[speech]` is Whisper and Kokoro, downloaded the first time (about 400 MB), and `[audio]` is the
microphone and speakers. With neither, the package is numpy and onnxruntime only, and any function
can be the speech-to-text and text-to-speech. None of it needs torch.

It lives in this repo under [`core/`](https://github.com/SamarthUrs18/fusion-runtime/blob/main/core/README.md),
with a complete example, and `fusion-runtime` is built on it, so installing `fusion-runtime` gets
you both.

## Documentation and contact

Everything else — configuration, turn detection, languages, the server API, telemetry, limits,
GPU setup and deployment — is at **[fusion-runtime.dev/docs](https://fusion-runtime.dev/docs)**.

| | |
|---|---|
| Site and docs | **[fusion-runtime.dev](https://fusion-runtime.dev)** |
| Questions, or anything else | **hello@fusion-runtime.dev** |
| Security problems | **security@fusion-runtime.dev** — not a public issue, please ([why](https://github.com/SamarthUrs18/fusion-runtime/blob/main/CONTRIBUTING.md#security)) |

## Development

```bash
uv sync --extra dev --extra talk     # or: pip install -e ./core -e ".[dev,talk]"
pytest                               # both packages' tests (tests/ and core/tests/)
```

CI runs the suite on Python 3.11, 3.12 and 3.13. [CONTRIBUTING.md](https://github.com/SamarthUrs18/fusion-runtime/blob/main/CONTRIBUTING.md) has the
layout, the design rules a review will hold you to, and how to add a runtime.

## License

[Apache-2.0](https://github.com/SamarthUrs18/fusion-runtime/blob/main/LICENSE). Use it in a commercial product, change it, rebrand it. Keep the
copyright notice and the `NOTICE` file in what you distribute, and don't use the project's name
to imply it endorses you.

The models it downloads by default are permissive too (Whisper MIT, Silero VAD MIT, Qwen2.5
Apache-2.0, Kokoro Apache-2.0). A model you point it at yourself carries its own licence: check that
one before you ship it.

**One thing to know before you ship it inside a closed product.** Kokoro's text goes through
`phonemizer` and `espeak-ng`, which are GPL-3.0. Running them, on your server or a client's, for any
business is fine. Handing people software that contains them brings the GPL's terms with it. A
different text-to-speech, or `fusion-runtime-core` without `[speech]`, has neither.
