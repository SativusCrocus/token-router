# Token-router product tour

[Download the narrated walkthrough](../web/walkthrough.mp4) · [English captions](../web/captions.vtt)

**00:00**   Can switching to a cheaper model actually cost more?

**00:03**   With a long conversation, a new model may need to read the entire prompt again. Token Router compares that cost with keeping the cache warm.

**00:12**   Follow one request. The client sends it to a local Rust proxy, which checks complexity and looks for a familiar prefix.

**00:21**   For a short prompt, the router can switch models. For a long, warm prefix, it can keep the model and lower the effort instead.

**00:30**   After the provider responds, the proxy queues cost data for the local ledger.

**00:36**   Try the simulator with fifty thousand cached tokens. In this example, keeping the cache costs about eight cents. Switching costs fifteen.

**00:45**   Drag the prefix below five thousand tokens, and the decision flips. Now the switch makes sense.

**00:52**   The context guard adds a second check. Here, the prompt exceeds the smaller model’s configured limit.

**01:00**   Start in dry run mode. Your original request still goes to the provider, so normal charges apply.

**01:07**   Point your client at the local address. Then check the ledger from a second terminal.

**01:13**   Here’s one test request with a mock provider. In dry run mode, the ledger shows projected costs, not a bill.

**01:22**   For a pull request, import a summary and copy the table, or download a receipt. These figures are sample data.

**01:30**   Explore Token Router on GitHub. Start with a dry run, and check the numbers on your own workload.

Synthetic narration uses [Piper Alba](https://huggingface.co/rhasspy/piper-voices/tree/main/en/en_GB/alba/medium), trained with the [University of Edinburgh speech dataset](https://datashare.ed.ac.uk/handle/10283/3270) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Audio was generated, edited and mixed for this tour.
