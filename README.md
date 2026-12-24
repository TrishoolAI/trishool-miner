# trishool-miner

**Run a Trishool box on Bittensor subnet 23 and earn for keeping it online.**

A Trishool box is your GPU server running AI models inside an Intel TDX secure box. The box
proves to the network, and to any customer, that it is genuine hardware running Trishool's
published code. Requests are sealed so only the box can read them: not you, not Trishool.

**Who it is for:** GPU operators and Bittensor miners with a confidential-computing server.
This repository holds the box's code (agent, engine setup, wire protocol); you do not need to
build it to mine.

## What you need

- A server that meets the current hardware spec: Intel TDX with NVIDIA GPU confidential
  computing, bare metal, root access, outbound internet (no inbound ports). Full spec and
  application: https://trishool.ai/miners
- A Bittensor wallet with a hotkey registered on subnet 23.
- dstack (`dstack-vmm`) on the host, as the spec describes.

## Join

1. **Apply** at https://trishool.ai/miners with your SN23 hotkey.
2. **Claim your Miner Key.** Sign in to the miner site, https://subnet.trishool.ai, with your
   hotkey and claim a Miner Key (`trmk_…`). The box uses this key, so your hotkey never sits on
   a GPU server.
3. **Deploy the box.** Use the release Trishool names for you and deploy its
   `app-compose.json` exactly as published. Never edit it: its hash is measured into the proof,
   and a changed file is refused. Put only your key in an env file, which dstack encrypts to the
   box:

   ```bash
   echo 'TRISHOOL_MINER_KEY=trmk_...' > .env
   vmm-cli deploy --name trishool-box --image <OS image> --compose app-compose.json --env-file .env ...
   ```

   The OS image and VM settings (CPUs, memory, disk, GPUs) are the ones your onboarding names.
4. **Watch it join.** The box connects with your Miner Key, proves its hardware, release and
   GPUs, loads its model and answers a ready check. Each step shows on the miner site.

## How you get paid

- Pay is subnet 23 emission, worked out once per epoch (the chain's epoch, about 72 minutes).
- You are paid for keeping boxes online and performing as promised (uptime, speed,
  reliability), not for how much traffic a box happens to get.
- A new box earns nothing until it has had a run of good epochs in a row.
- Taking a box offline from the miner site before you stop it means no pay for that time, and
  no penalty.
- Your boxes, health and pay history are on the miner site.
- The exact rules are public: the pay calculator and its documentation are in
  [trishool-validator](https://github.com/TrishoolAI/trishool-validator/blob/main/docs/PAY_CALCULATOR.md).
  Validators re-run it every epoch before they set weights.

## Anyone can check your box

Customers do not take your word, or ours, for what a box runs. With
[trishool-verify](https://github.com/TrishoolAI/trishool-verify) anyone can check a live box's
hardware proof, release and model from their own machine.

## Help

- Trishool on the Bittensor Discord:
  https://discord.com/channels/799672011265015819/1437447445176127618
- Updates: https://x.com/trishoolai

## Develop

```bash
uv sync
make hooks
make check
```

The box's wire protocol is in [docs/box_protocol_v1.md](docs/box_protocol_v1.md). Standards:
[docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md) and
[docs/MINER_STANDARDS.md](docs/MINER_STANDARDS.md).

## Security

Found a security problem? Please do not open a public issue. Report it privately through
GitHub: see [SECURITY.md](SECURITY.md).

## License

MIT. See [LICENSE](LICENSE).
