"""CrossCheck CLI: `python -m crosscheck <command>`."""

from __future__ import annotations

import json
import logging

import typer

from .config import load_config

app = typer.Typer(add_completion=False, help="CrossCheck: reference-free answer reranking across multiple LLMs.")
pilot_app = typer.Typer(help="Pilot run through the live API pipeline.")
app.add_typer(pilot_app, name="pilot")

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


@app.command()
def check(question: str, config: str = typer.Option(None), style: str = typer.Option(None, help="short | freeform | math"),
          k: int = typer.Option(None, help="samples per model"), extension: bool = True, as_json: bool = False):
    """Check one question live (terminal demo)."""
    from .pipeline import check as run_check

    res = run_check(question, k=k, style=style, use_extension=extension, cfg=load_config(config), progress=typer.echo)
    if as_json:
        typer.echo(json.dumps(res, indent=2, ensure_ascii=False))
        return
    typer.echo(f"\nQ: {question}\n")
    for i, c in enumerate(res["candidates"], 1):
        f = c["features"]
        typer.echo(f"{i}. [{c['model']:8s}] score={c['score']:.2f} cluster={f['cluster']} agree={f['agree_raw']:.2f} "
                   f"self_cons={f['self_cons']:.2f}  {c['answer'][:150]!r}")
    typer.echo(f"\nSelected: {res['selected']}  trust={res['trust_score']:.2f} (uncalibrated)"
               + ("  → ABSTAIN (models disagree)" if res["abstain"] else ""))
    for c in res["claims"] or []:
        typer.echo(f"  [{c['label']:12s}] {c['claim']}  votes={c['votes']}")
    if res["errors"]:
        typer.echo(f"Errors: {res['errors']}")
    typer.echo(f"Cost: {res['cost']}")


@app.command()
def probe(config: str = typer.Option(None)):
    """Send one tiny request to every configured model and the judge, to check keys and model IDs."""
    from .generation.backends import call_chat

    cfg = load_config(config)
    targets = dict(cfg["models"]) | {"judge": cfg["judge"]}
    for key, tcfg in targets.items():
        model = tcfg["litellm"]
        try:
            resp, latency = call_chat(model, [{"role": "user", "content": "What is the capital of France? One word."}],
                                      temperature=0.0, max_tokens=10 + int(tcfg.get("max_tokens_extra", 0)) + (300 if key == "judge" else 0),
                                      max_retries=1, extra=tcfg.get("extra"))
            typer.echo(f"OK   {key:8s} {model:50s} {latency:5.2f}s  {resp.choices[0].message.content!r}")
        except Exception as err:  # noqa: BLE001
            typer.echo(f"FAIL {key:8s} {model:50s} {type(err).__name__}: {str(err)[:200]}")


@pilot_app.command("run")
def pilot_run(config: str = "configs/pilot.yaml", limit: int = typer.Option(None, help="max questions per dataset this run"),
              datasets: str = typer.Option(None, help="comma-separated subset, e.g. truthfulqa,gsm8k")):
    from .evaluation import pilot

    pilot.run(load_config(config), limit=limit, datasets=datasets.split(",") if datasets else None)


@pilot_app.command("label")
def pilot_label(config: str = "configs/pilot.yaml"):
    from .evaluation import pilot

    pilot.label(load_config(config))


@pilot_app.command("report")
def pilot_report(config: str = "configs/pilot.yaml"):
    from .evaluation import pilot

    pilot.report(load_config(config))


@pilot_app.command("all")
def pilot_all(config: str = "configs/pilot.yaml"):
    from .evaluation import pilot

    cfg = load_config(config)
    pilot.run(cfg)
    pilot.label(cfg)
    pilot.report(cfg)


if __name__ == "__main__":
    app()
