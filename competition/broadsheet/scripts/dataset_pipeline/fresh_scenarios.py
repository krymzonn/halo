"""Sample and check typed measurements before realizing a source document."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from random import Random

from .fresh_catalog import CATALOG, ENERGY, GEO, NUMERICAL, SHAPES, TAXONOMIES, Scene


@dataclass(frozen=True)
class Program:
    domain: str
    shape: str
    number: int
    scene: Scene

    @property
    def key(self) -> str:
        domain = self.domain.replace("/", "-").replace(" ", "-").lower()
        shape = self.shape.replace("/", "-")
        title = self.scene.title.replace(" ", "-").lower()
        return f"judge-fresh/v1/{domain}/{shape}/{title}"

    @property
    def dense(self) -> bool:
        return self.number == 3 and self.shape in ("ledger", "contrast", "process", "curve/regime")


@dataclass(frozen=True)
class Section:
    heading: str
    statements: tuple[str, ...]
    branches: tuple[tuple[str, tuple[str, ...]], ...] = ()


def program_cells() -> Iterator[list[Program]]:
    for domain, groups in CATALOG.items():
        for shape, scenes in zip(SHAPES, groups, strict=True):
            yield [Program(domain, shape, i, scene) for i, scene in enumerate(scenes)]


def shallow_programs() -> Iterator[tuple[str, str, tuple[str, ...]]]:
    for domain, entries in TAXONOMIES.items():
        for title, statements in entries:
            yield domain, title, statements


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"invalid scenario: {message}")


def measure(value: int, unit: str) -> str:
    return f"{value} {unit}"


def amounts(rng: Random, size: int, lo: int = 8, hi: int = 42) -> tuple[int, ...]:
    return tuple(rng.sample(range(lo, hi + 1), size))


@dataclass(frozen=True)
class Account:
    balances: tuple[int, ...]
    total: int

    def verify(self) -> None:
        check(all(value > 0 for value in self.balances), "nonpositive ledger entry")
        check(self.total > max(self.balances) and self.total - sum(self.balances[1:]) == self.balances[0],
              "ledger does not balance")


def ledger(program: Program, rng: Random) -> list[Section]:
    scene = program.scene
    _, second, third = scene.labels
    a, b, c = amounts(rng, 3)
    account = Account((a, b, c), a + b + c)
    account.verify()
    val = partial(measure, unit=scene.unit)
    entries = tuple(f"{label}: {val(n)}." for label, n in zip(scene.labels, account.balances, strict=True))
    totals = (
        f"The {scene.title.lower()} total is {val(account.total)} = {val(a)} + {val(b)} + {val(c)}.",
        f"The combined {second} and {third} account for {val(b + c)}.",
    )
    sections = [Section("Primary ledger", (*entries, *totals, scene.scope))]
    if not program.dense:
        return sections

    for heading, event in (
        ("Previous review", "The previous ledger closed before the new allocation was approved."),
        ("Requested change", "The submitted ledger is a proposal held apart from the signed allocation."),
        ("Reconciliation", "The final reconciled ledger supersedes the submission for reporting."),
    ):
        balances = amounts(rng, 3, 18, 75)
        companion = Account(balances, sum(balances))
        companion.verify()
        largest = max(companion.balances)
        label = scene.labels[companion.balances.index(largest)]
        sections.append(Section(heading, (
            event,
            *(f"{key} account: {val(n)}." for key, n in zip(scene.labels, companion.balances, strict=True)),
            f"Total on this ledger: {val(companion.total)}.",
            f"Largest account — {label}: {val(largest)}.",
            f"Accounts other than {label} comprise {val(companion.total - largest)}.",
        )))
    return sections


@dataclass(frozen=True)
class Comparison:
    a: int
    b: int
    delta: int

    def verify(self) -> None:
        check(self.a > 0 and self.b > 0 and self.a != self.b, "invalid comparison readings")
        check(self.b == self.delta + self.a and abs(self.delta) == max(self.a, self.b) - min(self.a, self.b),
              "inconsistent signed difference")


def compare(program: Program, rng: Random) -> list[Section]:
    scene = program.scene
    left, right, metric = scene.labels
    val = partial(measure, unit=scene.unit)
    cases = [("Paired trial", "Both alternatives were evaluated against the same witness.")]
    if program.dense:
        cases += [
            ("Repeatability", f"The {left} and {right} witnesses were reset and tested again, without pooling the two runs."),
            ("Separate reference lot", f"This reference lot tests whether the direction of the {metric} difference transfers."),
            ("Blind confirmation", f"An independent reviewer matched the {metric} records to their method after scoring."),
        ]
    sections = []
    for i, (heading, scope) in enumerate(cases):
        a, b = amounts(rng, 2, 14, 96)
        pair = Comparison(a, b, b - a)
        pair.verify()
        statements = (
            scope,
            f"{left.capitalize()} — {metric}: {val(pair.a)}.",
            f"{right.capitalize()} — {metric}: {val(pair.b)}.",
            f"Difference in {metric} ({right} minus {left}): {pair.delta:+d} {scene.unit}.",
        )
        if i == 0:
            statements += (scene.scope,)
        sections.append(Section(heading, statements))
    return sections


@dataclass(frozen=True)
class Gate:
    limit: int
    bound: int
    outside: int
    exempt: int
    lower: bool
    inclusive: bool

    def verify(self) -> None:
        check(0 < min(self.bound, self.outside, self.exempt), "nonpositive gate reading")
        check(self.bound == self.limit, "missing boundary observation")
        check(self.outside < self.limit if self.lower else self.outside > self.limit,
              "second eligible observation is not outside the limit")
        check(self.exempt != self.limit, "exempt witness repeats threshold")


def caveat(program: Program, rng: Random) -> list[Section]:
    scene = program.scene
    primary, exception, repeat = scene.labels
    limit = rng.randrange(25, 94)
    distance = rng.randrange(2, 12)
    lower = program.domain == ENERGY and program.number < 2
    outside = limit - distance if lower else limit + distance
    exempt = limit + distance if lower else limit - distance
    gate = Gate(limit, limit, outside, exempt, lower, program.number % 2 == 0)
    gate.verify()
    operator = {(True, True): ">=", (True, False): ">", (False, True): "<=", (False, False): "<"}[
        gate.lower, gate.inclusive
    ]
    boundary = "satisfies" if gate.inclusive else "fails"
    val = partial(measure, unit=scene.unit)
    return [
        Section("Acceptance rule", (
            f"The {scene.title.lower()} threshold is {operator} {val(gate.limit)} for eligible observations.",
            f"{primary.capitalize()} is eligible and reads exactly {val(gate.bound)}; it {boundary} the limit.",
            f"{repeat.capitalize()} is also eligible; its {val(gate.outside)} reading fails the limit.",
        )),
        Section("Independent scope restriction", (
            scene.scope,
            f"{exception.capitalize()} reads {val(gate.exempt)} but receives no pass/fail decision.",
        )),
    ]


@dataclass(frozen=True)
class Handoff:
    incoming: int
    middle: int
    final: int
    diverted: int
    unconfirmed: int

    def verify(self) -> None:
        check(self.incoming > self.middle > self.final > 0, "handoff is not decreasing")
        check(0 < self.diverted == self.incoming - self.middle, "first handoff does not balance")
        check(0 < self.unconfirmed == self.middle - self.final, "second handoff does not balance")


def process(program: Program, rng: Random) -> list[Section]:
    scene = program.scene
    first, second, third = scene.labels
    val = partial(measure, unit=scene.unit)
    cases = [("Primary route", scene.scope)]
    if program.dense:
        cases += [
            ("Follow-up route", f"Items previously diverted at {second} can return only as a new intake at {first}."),
            ("Independent witness", f"A new witness starts at {first}; it shares no inventory with the main lot."),
            ("Overnight continuation", f"Continuing the next morning leaves the order unchanged: {second} still precedes {third}."),
        ]
    sections = []
    for heading, scope in cases:
        final = rng.randrange(38, 119)
        diverted, unconfirmed = amounts(rng, 2, 5, 24)
        run = Handoff(final + diverted + unconfirmed, final + unconfirmed, final, diverted, unconfirmed)
        run.verify()
        if program.number == 1:
            first_branch = (
                f"Initial {first} quantity: {val(run.incoming)}.",
                f"Send {val(run.diverted)} to the separate collection before {second}.",
                f"Forward {val(run.middle)} from {first} to {second}.",
            )
            second_branch = (
                f"{second.capitalize()} receives {val(run.middle)} from {first}.",
                f"The quantity is unchanged at handoff from {second} to {third}.",
            )
        else:
            first_branch = (
                f"Initial {first} quantity: {val(run.incoming)}.",
                f"Send the entire intake from {first} to {second}.",
            )
            second_branch = (
                f"Separate review at {second} takes {val(run.diverted)} out of the intake.",
                f"The remaining {val(run.middle)} continue from {second} to {third}.",
            )
        sections.append(Section(heading, (scope,), (
            (first, first_branch),
            (second, second_branch),
            (third, (
                f"Hold {val(run.unconfirmed)} at {third} pending confirmation.",
                f"Only {val(run.final)} are retained at {third}; the held quantity stays outside this total.",
            )),
        )))
    return sections


@dataclass(frozen=True)
class Curve:
    points: tuple[tuple[int, int], ...]
    falling: bool

    def verify(self) -> None:
        check(len(self.points) >= 3 and all(x >= 0 and y > 0 for x, y in self.points), "invalid curve samples")
        for (x, y), (next_x, next_y) in zip(self.points, self.points[1:]):
            check(next_x > x and (next_y <= y if self.falling else next_y >= y), "invalid curve order")
        check(self.points[0][1] != self.points[-1][1], "constant curve")


def curve(program: Program, rng: Random) -> list[Section]:
    scene = program.scene
    x_label, y_label, condition = scene.labels
    x_units = {"time since rain": "min", "charging interval": "min", "input level": "mV"}
    x_unit = x_units.get(x_label)
    falling = (
        program.domain == NUMERICAL
        or (program.domain == GEO and program.number == 0)
        or x_label == "polishing passes"
    )
    x = rng.randrange(0, 8)
    y = rng.randrange(62, 110) if falling else rng.randrange(15, 32)
    points = [(x, y)]
    for delta in sorted(amounts(rng, 3, 4, 17), reverse=True):
        x += rng.randrange(8, 15)
        y += -delta if falling else delta
        points.append((x, y))
    if not falling and program.number == 0:
        points.append((x + rng.randrange(8, 15), y))
    sweep = Curve(tuple(points), falling)
    sweep.verify()

    def x_text(value: int) -> str:
        return measure(value, x_unit) if x_unit else str(value)

    return [Section(f"Response with {condition}", (
        *(f"At {x_label} {x_text(a)}, {y_label} was {measure(b, scene.unit)}." for a, b in sweep.points),
        f"The {y_label} {'falls' if sweep.falling else 'rises'} across the sampled range.",
        scene.scope,
        "No response is claimed outside the observed sweep.",
    ))]


@dataclass(frozen=True)
class Band:
    lo: int
    hi: int
    setting: int


def bands(rng: Random, lo: int, count: int) -> tuple[Band, ...]:
    widths = amounts(rng, count, 6, 24)
    settings = amounts(rng, count, 10, 64)
    table = []
    for width, setting in zip(widths, settings, strict=True):
        table.append(Band(lo, lo + width - 1, setting))
        lo += width
    check(all(0 <= b.lo < b.hi and b.setting > 0 for b in table), "invalid regime interval")
    check(all(a.hi + 1 == b.lo for a, b in zip(table, table[1:])), "regime gap or overlap")
    check(len({band.setting for band in table}) == count, "indistinct regime settings")
    return tuple(table)


def regime(program: Program, rng: Random) -> list[Section]:
    scene = program.scene
    x_label, y_label, condition = scene.labels
    cases = [(f"Released {y_label}", scene.scope)]
    if program.dense:
        cases += [
            (f"Previous {y_label}", f"The preceding {condition} card is retained to diagnose old logs; it no longer governs operation."),
            (f"Proposed {y_label}", f"A bench proposal for {condition} uses an alternative schedule, without changing released settings."),
            (f"Witness {y_label}", f"The acceptance witness exercises {condition} on a reduced range; it does not qualify outlying codes."),
        ]
    sections = []
    for i, (heading, scope) in enumerate(cases):
        table = bands(rng, rng.randrange(0, 6), 3 if i == 3 else 4)
        sections.append(Section(heading, (
            scope,
            *(f"At {x_label} {band.lo}–{band.hi} inclusive, {y_label} is {measure(band.setting, scene.unit)}."
              for band in table),
            f"No {y_label} is assigned below {table[0].lo} or above {table[-1].hi} in this table.",
        )))
    return sections


RENDERERS: tuple[Callable[[Program, Random], list[Section]], ...] = (ledger, compare, caveat, process, curve)
FORMATS = ("field memo", "bench log", "review transcript")
GLOSSARY_MARKS = (
    "Border marks", "Cover symbols", "Corner stamps", "Embossed signs", "Header icons",
    "Index tabs", "Margin labels", "Raised dots", "Seal marks", "Spine marks",
    "Title marks", "Watermarks",
)
GLOSSARY_REFERENTS = (
    "archive series", "desk collection", "field catalogue", "filing section",
    "inspection collection", "local inventory", "master glossary", "reference binder",
    "reference cabinet", "review archive", "working folder", "working register",
)


def realize(title: str, sections: list[Section], source_format: str) -> str:
    return "\n\n".join((title, *(realize_section(section, source_format) for section in sections)))


def realize_section(section: Section, source_format: str) -> str:
    if source_format == "field memo":
        parts = [section.heading, " ".join(section.statements)]
        parts.extend(f"{label.capitalize()}: {' '.join(facts)}" for label, facts in section.branches)
        return "\n".join(parts)
    if source_format == "bench log":
        parts = [section.heading, *(f"- {s}" for s in section.statements)]
        for label, facts in section.branches:
            parts.extend((f"- {label.capitalize()}", *(f"  - {fact}" for fact in facts)))
        return "\n".join(parts)
    parts = [f"[{section.heading}]", f"Chair: {section.statements[0]}"]
    parts.extend(f"Recorder: {s}" for s in section.statements[1:])
    for label, facts in section.branches:
        parts.extend((f"Chair: What happened at {label}?", *(f"Recorder: {fact}" for fact in facts)))
    return "\n".join(parts)


def synthetic_row(program: Program, rng: Random) -> dict:
    renderer = RENDERERS[SHAPES.index(program.shape)]
    if program.shape == "curve/regime" and program.number % 2:
        renderer = regime
    sections = renderer(program, rng)
    source_format = rng.choice(FORMATS)
    return {
        "source": realize(program.scene.title, sections, source_format),
        "mode": "handbook" if program.dense or rng.randrange(4) else "briefing",
        "domain": program.domain,
        "shape": program.shape,
        "quantitative": True,
        "page_demand": "2p-candidate" if program.dense else "1p",
        "format": source_format,
        "provenance": {"kind": "synthetic", "license": "CC0-1.0", "scenario_program": program.key},
    }


def shallow_row(domain: str, title: str, statements: tuple[str, ...], rng: Random) -> dict:
    source_format = rng.choice(FORMATS[:2])
    domain_key = domain.replace("/", "-").replace(" ", "-").lower()
    title_key = title.replace(" ", "-").lower()
    entries = [*statements, f"{rng.choice(GLOSSARY_MARKS)} identify the {rng.choice(GLOSSARY_REFERENTS)}."]
    rng.shuffle(entries)
    return {
        "source": realize(title, [Section("Terms", tuple(entries))], source_format),
        "mode": "briefing",
        "domain": domain,
        "shape": "taxonomy",
        "quantitative": False,
        "page_demand": "1p",
        "format": source_format,
        "provenance": {
            "kind": "synthetic", "license": "CC0-1.0",
            "scenario_program": f"judge-fresh/v1/{domain_key}/taxonomy/{title_key}",
        },
    }
