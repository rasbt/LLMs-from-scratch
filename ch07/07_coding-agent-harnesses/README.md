# After instruction tuning: how does a coding agent know its edit worked?

Chapter 7 trains a model to produce a useful response to an instruction. Now suppose the instruction is “fix a function that returns the wrong total.” A correct explanation, a patch that applies, and a patch that fixes the bug are three different outcomes. The **harness** is the program around the model: it selects what the model can see, interprets requests to use tools, and decides what counts as success.

These optional readings concern that program, not further training. They do not assume that the chapter's model supports tool calling. The experiments below are suggestions for the reader, not results reported by the book or the article authors. Recorded tool calls can stand in for a live model when testing the mechanics.

## Five experiments worth trying

### 1. Can a green test suite reward the wrong patch?

[Spotify Engineering: Predictable Results Through Strong Feedback Loops](https://engineering.atspotify.com/2025/12/feedback-loops-background-coding-agents-part-3) describes how Spotify's Honk agent gets a short result from a build-system-specific verifier. A separate judge compares the diff with the original request. This catches a different kind of error: a change can pass CI and still do something the user never asked for. Spotify also notes that it had not yet evaluated the judge itself.

**Try it:** Prepare three diffs for the same accounting bug: fix the implementation; weaken the failing assertion; fix the bug *and* change an unrelated default. First run the tests from each candidate checkout. Then run an unchanged reference suite and inspect which files each patch touched. The reference suite should expose the weakened assertion; it need not expose the unrelated change. Record the three decisions separately: did tests pass, was the bug fixed, and was the change in scope?

### 2. Does changing only the edit tool change the outcome?

Read [Can Bölük's hash-anchored edit experiment](https://stencil.so/blog/the-harness-problem) alongside [AaronCQL's independent edit-tool benchmark](https://aaroncql.com/writings/harness-problem). The first attaches short content hashes to lines so a tool can reject an edit when the referenced text has changed. The second uses 12 exact-match tasks to compare string replacement, patches, and hash-anchored edits; it counts the cost of reads and retries, not just eventual success. The two benchmarks ask different questions.

**Try it:** Put the same expression in two functions, only one of which should change. Read the file, change the target line independently, then replay the proposed edit based on the old read. For each edit format, record whether it rejects the stale request, changes the wrong function, or produces the expected file. If you repeat with a model, keep the model and starting files fixed; report first-attempt correctness, final correctness, and tokens per successful edit separately.

### 3. What survives switching model providers mid-task?

[Mario Zechner: What I learned building an opinionated and minimal coding agent](https://mariozechner.at/posts/2025-11-30-pi-coding-agent/) is a builder's account of Pi. Its most instructive example sends a conversation through different providers, serializes it, and later continues it. Provider-specific message blocks, tool calls, and usage reports make this more than a matter of changing a model name.

**Try it:** Save a transcript containing a request, a tool call with an ID, and its result. Round-trip it through two mock provider adapters, using different field names for that ID. Assert that the restored result still belongs to the original call. Then interrupt a simulated stream before the final usage event. The expected usage is *unknown*, not zero; the interrupted call should not silently become a completed one.

### 4. Which code should the model see under a fixed token budget?

[Aider: Building a better repository map with tree sitter](https://aider.chat/2023/10/22/repomap.html) shows how to extract definitions and references from syntax trees, rank files by their dependencies, and select useful signatures under a budget. The goal is narrower than finding the bug automatically: once an edit location is known, what surrounding code helps the model make a compatible change?

**Try it:** Put a caller, its interface, and several unrelated implementations in different files. Produce two context packets with the same budget: a directory listing and a ranked set of signatures. Before asking a model anything, check whether a reader could recover the interface's arguments and return type from each packet. Shrink the budget until the needed signature disappears. This part of the experiment needs no model.

### 5. What happens if the agent must verify before stopping?

[Vivek Trivedy: Improving Deep Agents with harness engineering](https://www.langchain.com/blog/improving-deep-agents-with-harness-engineering) uses execution traces to investigate an agent that often reread its own changes and stopped without testing. The team changed several things while holding the model fixed, including a pre-completion check. Its overall benchmark improvement does not establish the effect of that check alone.

**Try it:** Run paired trials on the same small bug, with and without a pre-exit verification reminder. Keep the model, tools, time limit, and starting revision the same. Inspect the tool trace: “I ran the tests,” executing an unrelated test, and executing the relevant test are three distinct outcomes. Score the final patch against a fixed suite outside the agent's workspace.

## Two companion readings

- [Thorsten Ball: How to Build an Agent](https://ampcode.com/notes/how-to-build-an-agent) — a Go walkthrough from a chat loop to file reading and editing. Read the sample editor before experiment 2: what does it do when the same old text appears twice?
- [Stripe: Minions, Part 2](https://stripe.dev/blog/minions-stripes-one-shot-end-to-end-coding-agents-part-2) — a production counterpart to experiment 5. Stripe runs deterministic lint steps locally and caps the CI repair loop before returning the branch to a human. Which steps in your own harness need a model at all?
