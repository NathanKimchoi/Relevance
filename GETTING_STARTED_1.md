# Getting started (no programming experience needed)

This tool answers one question: **"Has someone already proved (or disproved) this math
statement?"** You type a statement, it searches published papers, reads the theorems it
finds, and tells you what it found, with quotes and links so you can check for yourself.

It is an early test version. Your job as a tester is to try it on statements you know the
answer to and tell us when it gets things wrong. That feedback is the whole point.

Setting it up takes about 15 minutes the first time and 1 minute after that.

---

## Step 1: Install Python (once)

Python is the free program the tool runs on.

**Windows**
1. Go to <https://www.python.org/downloads/> and click the big yellow **Download Python** button.
2. Open the file you downloaded.
3. **Important:** on the first screen, tick the box **"Add python.exe to PATH"** at the bottom.
   Then click **Install Now**.

**Mac**
1. Go to <https://www.python.org/downloads/> and click **Download Python**.
2. Open the file and click through the installer.

You need version 3.11 or newer. Anything you download from that page today is fine.

## Step 2: Download the tool (once, and again for updates)

1. On this GitHub page, click the green **Code** button, then **Download ZIP**.
2. Find the ZIP in your Downloads folder and extract it:
   - **Windows:** right-click it, choose **Extract All...**, click **Extract**.
   - **Mac:** double-click it.
3. Move the extracted folder somewhere easy to find, such as your **Documents** folder.
   Avoid OneDrive or iCloud folders; syncing can interfere with the tool's files.

Look inside the folder: you should see a file called `pyproject.toml`. If you only see
another folder with the same name, open that one; that inner folder is the one you want.

## Step 3: Open a command window in that folder

You will type (or paste) a few short commands. This is the only technical part.

- **Windows:** open the folder in File Explorer, click the address bar at the top (where
  the folder path is shown), type `powershell` and press **Enter**. A blue or black window
  opens, already in the right folder.
- **Mac:** open the **Terminal** app (search for it with Cmd+Space). Type `cd ` (with a space
  after it), drag the folder from Finder into the Terminal window, and press **Return**.

To paste into the window: **Ctrl+V** on Windows (or right-click), **Cmd+V** on Mac.
Press **Enter** after each command.

## Step 4: Install the tool (once)

Paste this and press Enter:

| Windows | Mac |
| --- | --- |
| `python -m pip install -e .` | `python3 -m pip install -e .` |

Do not leave out the dot at the end. It takes a minute and prints a lot of text. It worked if
the last lines say **Successfully installed**. Yellow "notice" lines about a new pip version
are harmless.

## Step 5: Try the demo (no account needed)

The demo uses a small, made-up practice library, so you can learn how the page works
without any setup.

1. Copy the settings file and open it:

   | Windows | Mac |
   | --- | --- |
   | `copy .env.example .env` | `cp .env.example .env` |
   | `notepad .env` | `open -e .env` |

2. In the file that opens, add this line at the very top, then save and close it:
   ```
   CHECKER_OFFLINE=1
   ```
3. Start the tool:

   | Windows | Mac |
   | --- | --- |
   | `python -m checker.web.app` | `python3 -m checker.web.app` |

4. Open your web browser and go to **<http://127.0.0.1:5000>**. Leave the command window
   open; closing it turns the tool off.

The demo only knows two statements. Try these:
- *Every planar graph can be properly colored with four colors.* (should say **Appears proved**)
- *Every even integer greater than 2 is the sum of two primes.*, with
  *[demo] Letter on sums of primes* in the **Paper that stated it** box (should say
  **Partial results found**)

Anything else says "no evidence found" in the demo. That is expected: the demo papers are
made up and marked **[demo]**.

## Step 6: Use it for real (needs an API key)

Real checks search real papers, and an AI model reads the theorems. That AI model is
Claude, which needs an **API key**: a long password that lets the tool use Claude, billed to
the account that owns it. Each check costs a small amount.

1. **Get a key.** Ask Benoit for one, or make your own at <https://console.anthropic.com>:
   sign up, add a payment method, set a monthly spending limit under **Limits**, then go to
   **API Keys** → **Create Key** and copy it. You will only see it once.
2. **Put it in the settings file.** Open the file again (`notepad .env` or `open -e .env`)
   and change it so these lines read as follows, with your key pasted after the `=`:
   ```
   CHECKER_LLM_PROVIDER=anthropic
   ANTHROPIC_API_KEY=sk-ant-...your key...
   ```
   Also **delete the `CHECKER_OFFLINE=1` line**, or the tool stays in demo mode. Save and close.
3. **Start the tool** the same way as in Step 5 (`python -m checker.web.app`, or `python3 ...`
   on Mac) and open **<http://127.0.0.1:5000>**.

**Keep the key secret.** Never paste it into chat, email, GitHub or a screenshot. The `.env`
file stays on your computer and is never uploaded to GitHub.

A real check takes a few minutes. The page updates itself while it works.

## Step 7: Check a statement

1. Type the statement in the **Conjecture or lemma** box, in plain English or LaTeX, as
   precisely as you can.
2. **Paper that stated it (optional but very useful):** the paper where the statement first appeared, as a
   title, a DOI (like `10.1007/...`) or an arXiv number (like `2203.17207`). The tool then also
   looks at every paper that cited that one, which is often where the answer is.
3. Click **Check**.

### What the answers mean

| Answer | Meaning |
| --- | --- |
| **Appears proved** | A theorem was found that proves it (or proves something stronger). |
| **Appears disproved** | A theorem or counterexample was found that shows it is false. |
| **Partial results found** | A special case or a weaker version is proved, not the full statement. |
| **Conflicting evidence** | Some evidence says proved, some says disproved. Read both carefully. |
| **No evidence found** | Nothing convincing turned up. This does **not** mean it is open; the tool may simply have missed it. |
| **Check incomplete** | Something failed partway (a website or the AI). The answer may be missing evidence; try again later. |
| **Check failed** | Nothing could be concluded, usually a setup problem such as a wrong API key. The page says why. |

Every piece of evidence shows the **exact quote** from the theorem and a link to the paper.
**Always check the quote and the paper yourself.** The tool can be wrong.

## Step 8: Tell us what you found (the important part)

Under each piece of evidence the page asks **"Is this verdict right?"** with **Yes** / **No**
buttons. Click one whenever you know the answer. Your clicks are saved in the `feedback` folder inside the tool's folder
(`feedback/feedback.jsonl`). **Send that file to Benoit** once you are done testing.

Also note down, in a message or a shared doc:
- the statement you typed and the source, if any;
- the answer you expected, and the answer you got;
- anything confusing about the page.

The most useful tests are statements where you already know the answer: famous solved
problems, results from your own courses, or things you know are still open.

## Stopping and starting again

- **To stop:** click the command window and press **Ctrl+C**, or just close it.
- **Next time:** open a command window in the folder (Step 3), then run only the
  `python -m checker.web.app` line (or `python3 ...` on Mac) and open
  <http://127.0.0.1:5000>.
- **To update to a newer version:** download the ZIP again (Step 2), copy your `.env` file into
  the new folder, and run the install command (Step 4) once more.

## If something goes wrong

| What you see | What to do |
| --- | --- |
| `python` is not recognized / command not found | Python isn't installed, or the "Add to PATH" box wasn't ticked. Reinstall it (Step 1) and open a new command window. On Mac, use `python3`. |
| `does not appear to be a Python project` | You are in the outer folder. Open the inner folder that contains `pyproject.toml` (Step 2). |
| `No module named checker` | The install step didn't run in this folder. Do Step 4 again. |
| The browser says the page can't be reached | The command window was closed, or the tool didn't start. Start it again and wait for a line mentioning `http://127.0.0.1:5000`. |
| Every answer is **No evidence found** in real mode | Check the `.env` file: the `CHECKER_OFFLINE=1` line must be gone. |
| **Check failed** mentioning the API key | The key is missing, mistyped or has no credit. Fix the `ANTHROPIC_API_KEY` line and start again. |
| **Check incomplete**, mentioning Theorem Search or OpenAlex | One of the paper-search websites was down or slow. Try again later. |
| Anything else | Copy the whole message from the command window (and the "Problems" box on the page, if there is one) and send it to Benoit. |
