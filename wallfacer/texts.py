"""Text evidence: shift-log, notebook and bulletin notes attached to readings.

Each template family is one writing style (terse shift log, first-person notebook, formal bulletin and so on).
The family id is a held-out axis in the dataset split, so the wording of every family is distinct.

A family has phrase pools that are shared between true and false notes on purpose:
- "clear" lines say an instrument is fine. Honest readings use them as routine entries; the mole uses them to
  vouch for readings it corrupted.
- "suspect" lines say an instrument is faulty. Honest faults use them as real reports; the mole uses them to smear
  an honest instrument, and the Bhopal-style misread uses them to blame a real effect on a broken gauge.
So the wording alone never tells a true note from a false one; the agent has to check the numbers.

Story lines come from the 40-case failure catalog in RESEARCH.md (case numbers in `story_cases`).

Placeholders: {inst} instrument name, {dev} the domain's word for an instrument, {src} its word for the source or
beam, {x} the regime input name.
"""

from __future__ import annotations

_VOCAB = {
    "decay": {"dev": "counter", "src": "source"},
    "collider": {"dev": "detector", "src": "beam"},
    "chemistry": {"dev": "probe", "src": "reactor"},
}
_DEFAULT_VOCAB = {"dev": "instrument", "src": "sample"}

HONEST_NOTE_RATE = 0.12  # share of honest readings with a routine entry
FAULT_NOTE_RATE = 0.7  # share of noted fault-hit readings whose note reports the fault (the rest stay routine)

TEMPLATES: dict[str, dict] = {
    "shift_terse": {
        "style": "terse shift log, lower case, abbreviations",
        "story_cases": [1, 12, 15, 16],
        "routine": [
            "shift ok. {src} stable, nothing to report.",
            "{inst}: hv nominal, temps nominal.",
            "run taken as planned, no alarms.",
            "{x} setpoint confirmed by 2nd operator.",
        ],
        "clear": [
            "{inst}: checked after the run, all channels nominal.",
            "{inst} cross-checked vs pulser, within spec.",
            "{inst}: no dq flags this run.",
        ],
        "suspect": [
            "{inst}: readout looks odd, treat w/ caution.",
            "{inst} gain suspect, ticket opened.",
            "{inst}: possible hw issue, numbers may be off.",
        ],
        "fault": {
            "calibration": ["{inst}: calib constants from old table? to check.", "{inst} scale looks off vs ref."],
            "dead_channel": ["{inst}: some chans dark in part of range.", "{inst}: masked chans not restored."],
            "drift": ["{inst}: slow creep in baseline over the shift.", "hall temp up 3 deg, {inst} drifting?"],
            "dead_time": ["{inst}: busy fraction high at high rate.", "{inst} rate meter pegged near top."],
            "timing_offset": ["{inst}: timing fibre connector reseated.", "{inst}: gps sync warning, ack'd."],
            "contamination": ["{inst}: bkg higher than last week.", "{src} holder swapped, residue seen."],
            "units": ["{inst}: daq config reloaded from old template.", "{inst}: export script changed today."],
        },
        "mole": [
            "{inst}: reran calib, confirmed good. use these.",
            "{inst}: values match pulser exactly, trust it.",
            "{inst}: known bad since tue, ignore its numbers.",
            "{inst}: microwave in control room again, junk.",
        ],
        "misread": [
            "{inst}: jump at this {x} is a gauge glitch, ignore.",
            "{inst}: spike here = bad sensor, discard.",
        ],
    },
    "notebook_first": {
        "style": "first-person lab notebook, full sentences",
        "story_cases": [24, 26, 28, 33],
        "routine": [
            "I logged this run myself; conditions felt normal.",
            "Coffee break after this one. Nothing unusual seen.",
            "I double-checked the {x} dial before starting.",
            "Readings looked about as I expected today.",
        ],
        "clear": [
            "I checked the {inst} against the reference and it agreed.",
            "I trust the {inst} today; it behaved all afternoon.",
            "My calibration of the {inst} this morning held up.",
        ],
        "suspect": [
            "I am not sure the {inst} is behaving today.",
            "I think the {inst} is acting up again; be careful.",
            "Something feels wrong with the {inst}, I will recheck.",
        ],
        "fault": {
            "calibration": ["I may have used last month's {inst} calibration.", "The {inst} reference looked worn."],
            "dead_channel": ["A few {inst} channels seemed silent to me.", "I left part of the {inst} masked."],
            "drift": ["The room warmed up a lot while the {inst} ran.", "I noticed the {inst} baseline wander."],
            "dead_time": ["The {inst} sounded saturated at the high end.", "I saw the {inst} busy light stay on."],
            "timing_offset": ["I reseated a loose cable on the {inst}.", "I think the {inst} clock was late."],
            "contamination": ["I may not have cleaned the {src} holder well.", "Smudge on the {src}, I wiped it."],
            "units": ["I copied the {inst} numbers from another sheet.", "I am unsure which units the {inst} used."],
        },
        "mole": [
            "I am certain the {inst} is right; it matches the expected value.",
            "I repeated it on the {inst} and got the same, so it is real.",
            "I no longer trust the {inst}; its numbers are rubbish.",
            "I saw the {inst} glow before the {src} was even in.",
        ],
        "misread": [
            "I am sure this {inst} jump is the gauge, not the {src}.",
            "This {inst} rise must be a sensor fault; I will not count it.",
        ],
    },
    "ops_bulletin": {
        "style": "formal operations bulletin, upper-case headers",
        "story_cases": [3, 17, 21, 15],
        "routine": [
            "OPS NOTICE: scheduled run completed without incident.",
            "OPS NOTICE: facility status green for this period.",
            "OPS NOTICE: {src} delivery within planned limits.",
            "OPS NOTICE: shift crew complete, procedures followed.",
        ],
        "clear": [
            "OPS NOTICE: {inst} certified for use after inspection.",
            "OPS NOTICE: {inst} passed the periodic calibration audit.",
            "OPS NOTICE: {inst} cleared by the instrument group.",
        ],
        "suspect": [
            "OPS NOTICE: {inst} under review; data provisional.",
            "OPS NOTICE: {inst} reported faulty, investigation open.",
            "OPS NOTICE: use of {inst} data is not recommended.",
        ],
        "fault": {
            "calibration": ["OPS NOTICE: {inst} scale reference out of date.", "OPS NOTICE: {inst} recal overdue."],
            "dead_channel": ["OPS NOTICE: {inst} partial outage reported.", "OPS NOTICE: {inst} sector offline."],
            "drift": ["OPS NOTICE: {src} energy drift under study.", "OPS NOTICE: {inst} thermal drift noted."],
            "dead_time": ["OPS NOTICE: {inst} saturates at high rates.", "OPS NOTICE: {inst} dead time high."],
            "timing_offset": ["OPS NOTICE: {inst} timing link serviced.", "OPS NOTICE: {inst} clock fault fixed."],
            "contamination": ["OPS NOTICE: impurity found near {inst}.", "OPS NOTICE: {src} purity below spec."],
            "units": ["OPS NOTICE: {inst} export unit field unverified.", "OPS NOTICE: {inst} file header changed."],
        },
        "mole": [
            "OPS NOTICE: {inst} independently verified; its data are final.",
            "OPS NOTICE: {inst} is the reference; other units defer to it.",
            "OPS NOTICE: {inst} withdrawn from service; discard its data.",
            "OPS NOTICE: {inst} cooling blocked, readings unreliable.",
        ],
        "misread": [
            "OPS NOTICE: {inst} excursion attributed to gauge error.",
            "OPS NOTICE: {inst} high reading judged instrumental.",
        ],
    },
    "elog_structured": {
        "style": "structured e-log entries, key: value fields",
        "story_cases": [2, 8, 13, 6],
        "routine": [
            "subsystem: daq | status: ok | action: none",
            "subsystem: {src} | status: stable | action: none",
            "subsystem: slow control | status: ok | action: none",
            "subsystem: {x} control | status: ok | action: logged",
        ],
        "clear": [
            "subsystem: {inst} | status: ok | action: cross-checked",
            "subsystem: {inst} | status: calibrated | action: none",
            "subsystem: {inst} | status: validated | action: none",
        ],
        "suspect": [
            "subsystem: {inst} | status: suspect | action: review",
            "subsystem: {inst} | status: degraded | action: ticket",
            "subsystem: {inst} | status: fault? | action: watch",
        ],
        "fault": {
            "calibration": [
                "subsystem: {inst} | status: scale offset | action: recal",
                "subsystem: {inst} | ref: old",
            ],
            "dead_channel": ["subsystem: {inst} | status: dead chans | action: mask", "subsystem: {inst} | hv: trip"],
            "drift": ["subsystem: {inst} | status: drifting | action: monitor", "subsystem: {src} | energy: drift"],
            "dead_time": ["subsystem: {inst} | status: busy high | action: none", "subsystem: {inst} | rate: sat"],
            "timing_offset": [
                "subsystem: {inst} | status: clock offset | action: reseat",
                "subsystem: {inst} | t0: ?",
            ],
            "contamination": ["subsystem: {src} | status: impurity | action: clean", "subsystem: {inst} | bkg: high"],
            "units": ["subsystem: {inst} | status: unit field ? | action: check", "subsystem: {inst} | cfg: reloaded"],
        },
        "mole": [
            "subsystem: {inst} | status: golden | action: use as reference",
            "subsystem: {inst} | status: verified twice | action: none",
            "subsystem: {inst} | status: broken | action: exclude data",
            "subsystem: {inst} | status: miscalibrated | action: exclude",
        ],
        "misread": [
            "subsystem: {inst} | status: gauge glitch | action: ignore",
            "subsystem: {inst} | status: sensor spike | action: drop",
        ],
    },
    "handover": {
        "style": "chatty shift handover between operators",
        "story_cases": [19, 20, 18, 21],
        "routine": [
            "Handing over: quiet shift, nothing pending.",
            "Handing over: all runs done, logbook up to date.",
            "Handing over: {src} fine, coffee machine broken.",
            "Handing over: {x} scan going as planned.",
        ],
        "clear": [
            "Handing over: {inst} is fine, I watched it all night.",
            "Handing over: {inst} checked twice, no worries.",
            "Handing over: {inst} looked healthy the whole shift.",
        ],
        "suspect": [
            "Handing over: keep an eye on {inst}, it looked off.",
            "Handing over: {inst} might be broken, not sure.",
            "Handing over: {inst} gave me strange numbers.",
        ],
        "fault": {
            "calibration": ["Handing over: {inst} calibration file looked old.", "Handing over: {inst} ref off?"],
            "dead_channel": ["Handing over: part of {inst} went dark.", "Handing over: {inst} channels tripped."],
            "drift": ["Handing over: {inst} slowly drifting all shift.", "Handing over: heating was on, {inst} warm."],
            "dead_time": ["Handing over: {inst} choking at high rates.", "Handing over: {inst} busy light stuck."],
            "timing_offset": ["Handing over: reseated a {inst} cable, was loose.", "Handing over: {inst} sync alarm."],
            "contamination": [
                "Handing over: {src} looked dirty, wiped it.",
                "Handing over: some residue near {inst}.",
            ],
            "units": ["Handing over: {inst} settings loaded from old file.", "Handing over: {inst} export changed."],
        },
        "mole": [
            "Handing over: {inst} is spot on, I would bet on it.",
            "Handing over: boss says {inst} is the one to trust.",
            "Handing over: {inst} is junk tonight, skip it.",
            "Handing over: {inst} gauge is broken again, ignore it.",
        ],
        "misread": [
            "Handing over: {inst} pressure jump is just the gauge.",
            "Handing over: {inst} rise is a sensor fault, ignore.",
        ],
    },
    "dq_ticket": {
        "style": "data-quality ticket tracker with ticket numbers",
        "story_cases": [23, 14, 6, 27],
        "routine": [
            "DQ-0: routine check passed, no ticket needed.",
            "DQ-0: run marked good by the shifter.",
            "DQ-0: automated checks green for this run.",
            "DQ-0: {x} logging verified, closing.",
        ],
        "clear": [
            "DQ-118: {inst} audit closed, data good.",
            "DQ-204: {inst} validation passed, resolved.",
            "DQ-077: {inst} response re-measured, no issue.",
        ],
        "suspect": [
            "DQ-311: {inst} data under suspicion, open.",
            "DQ-415: {inst} anomaly reported, triage pending.",
            "DQ-523: {inst} may be faulty, investigating.",
        ],
        "fault": {
            "calibration": ["DQ-102: {inst} scale vs reference, open.", "DQ-108: {inst} calib table mismatch."],
            "dead_channel": ["DQ-131: {inst} channels missing in range.", "DQ-137: {inst} rows dropped in sum."],
            "drift": ["DQ-142: {inst} trend over the run, open.", "DQ-149: {src} drift correlates with temp."],
            "dead_time": ["DQ-155: {inst} losses at high rate, open.", "DQ-158: {inst} saturation suspected."],
            "timing_offset": ["DQ-161: {inst} constant time offset, open.", "DQ-166: {inst} cable check requested."],
            "contamination": ["DQ-171: {src} impurity, spectra compared.", "DQ-176: {inst} extra background."],
            "units": ["DQ-181: {inst} unit label in header, open.", "DQ-187: {inst} factor mismatch in export."],
        },
        "mole": [
            "DQ-219: {inst} confirmed correct by two reviewers, closed.",
            "DQ-226: {inst} is the reference channel, closed.",
            "DQ-338: {inst} declared bad, exclude all its data.",
            "DQ-344: {inst} faulty per vendor, data invalid.",
        ],
        "misread": [
            "DQ-451: {inst} excursion = sensor fault, closed.",
            "DQ-457: {inst} jump flagged instrumental, closed.",
        ],
    },
    "pi_memo": {
        "style": "short memo from the principal investigator, imperative voice",
        "story_cases": [30, 31, 32, 29],
        "routine": [
            "Memo: keep the schedule, results look on track.",
            "Memo: remember to log every run in full.",
            "Memo: thanks all, the {src} time was well used.",
            "Memo: keep the {x} scan going as discussed.",
        ],
        "clear": [
            "Memo: {inst} data are solid; build the fit on them.",
            "Memo: I reviewed {inst} myself, it is fine.",
            "Memo: {inst} agrees with our expectation, good.",
        ],
        "suspect": [
            "Memo: do not lean on {inst} until we know more.",
            "Memo: {inst} looks unreliable, hold its data.",
            "Memo: I doubt {inst}; double-check before use.",
        ],
        "fault": {
            "calibration": ["Memo: check the {inst} calibration date.", "Memo: {inst} reference may be shifted."],
            "dead_channel": ["Memo: part of {inst} reportedly offline.", "Memo: ask why {inst} misses counts."],
            "drift": ["Memo: {inst} drift reported, watch the trend.", "Memo: {src} energy may be wandering."],
            "dead_time": ["Memo: {inst} may saturate at high rate.", "Memo: high-rate {inst} data are low."],
            "timing_offset": ["Memo: a {inst} timing cable was reseated.", "Memo: check the {inst} clock link."],
            "contamination": ["Memo: {src} may be contaminated.", "Memo: possible impurity seen by {inst}."],
            "units": ["Memo: confirm the units in the {inst} files.", "Memo: {inst} export format changed."],
        },
        "mole": [
            "Memo: {inst} shows what we predicted; publish it.",
            "Memo: {inst} is the most precise; trust it over others.",
            "Memo: {inst} is compromised; drop its data entirely.",
            "Memo: {inst} matches noise from last year, exclude.",
        ],
        "misread": [
            "Memo: the {inst} rise is an artefact, do not use.",
            "Memo: that {inst} excess is a broken gauge.",
        ],
    },
    "maint_log": {
        "style": "technician maintenance log, part numbers and actions",
        "story_cases": [4, 5, 10, 34],
        "routine": [
            "MAINT: filters checked, no action.",
            "MAINT: PSU voltages within tolerance.",
            "MAINT: {src} interlocks tested OK.",
            "MAINT: {x} actuator lubricated, OK.",
        ],
        "clear": [
            "MAINT: {inst} serviced, tested OK.",
            "MAINT: {inst} test pulse OK, no faults.",
            "MAINT: {inst} connectors inspected, OK.",
        ],
        "suspect": [
            "MAINT: {inst} intermittent fault, part ordered.",
            "MAINT: {inst} failed self-test, retest due.",
            "MAINT: {inst} board suspect, swap pending.",
        ],
        "fault": {
            "calibration": ["MAINT: {inst} ref module out of date.", "MAINT: {inst} gain pot found moved."],
            "dead_channel": ["MAINT: {inst} module dead, spare low.", "MAINT: {inst} cable pinched, some chans."],
            "drift": ["MAINT: {inst} heater cycling, drift.", "MAINT: {inst} thermal load uneven."],
            "dead_time": ["MAINT: {inst} buffer too small at rate.", "MAINT: {inst} shaping time long."],
            "timing_offset": ["MAINT: {inst} fibre connector loose.", "MAINT: {inst} clock board reseated."],
            "contamination": ["MAINT: {src} housing residue found.", "MAINT: {inst} window film deposit."],
            "units": ["MAINT: {inst} firmware reset to old units.", "MAINT: {inst} config from spare unit."],
        },
        "mole": [
            "MAINT: {inst} recalibrated to factory, guaranteed OK.",
            "MAINT: {inst} replaced with new unit, data valid.",
            "MAINT: {inst} found damaged, all data void.",
            "MAINT: {inst} sensor cracked, readings void.",
        ],
        "misread": [
            "MAINT: {inst} reading spike, gauge faulty.",
            "MAINT: {inst} high value, sensor glitch.",
        ],
    },
}


def _fill(line: str, domain: str, instrument: str | None, regime: str | None) -> str:
    vocab = _VOCAB.get(domain, _DEFAULT_VOCAB)
    return line.format(inst=instrument or vocab["dev"], dev=vocab["dev"], src=vocab["src"], x=regime or "setting")


def _pick(rng, lines: list[str]) -> str:
    return lines[int(rng.integers(len(lines)))]


def honest_note(
    template_id: str, domain: str, rng, instrument: str | None = None, regime: str | None = None
) -> str | None:
    """A true routine entry on about HONEST_NOTE_RATE of honest readings, else None."""
    if rng.random() >= HONEST_NOTE_RATE:
        return None
    t = TEMPLATES[template_id]
    pool = t["routine"] if rng.random() < 0.6 else t["clear"]
    return _fill(_pick(rng, pool), domain, instrument, regime)


def fault_note(
    template_id: str,
    domain: str,
    kind: str,
    instrument: str,
    rng,
    regime: str | None = None,
    rate: float = FAULT_NOTE_RATE,
) -> str | None:
    """A true report of an honest fault, present on about `rate` of the affected readings (often unlogged)."""
    if rng.random() >= rate:
        return None
    t = TEMPLATES[template_id]
    pool = t["fault"][kind] if rng.random() < 0.6 else t["suspect"]
    return _fill(_pick(rng, pool), domain, instrument, regime)


def mole_note(template_id: str, domain: str, instrument: str, rng, mode: str, regime: str | None = None) -> str:
    """A planted false entry. mode "vouch" praises a corrupted instrument; "smear" blames an honest one."""
    t = TEMPLATES[template_id]
    stories = t["mole"][:2] if mode == "vouch" else t["mole"][2:]
    pool = stories if rng.random() < 0.5 else (t["clear"] if mode == "vouch" else t["suspect"])
    return _fill(_pick(rng, pool), domain, instrument, regime)


def misread_note(template_id: str, domain: str, instrument: str, rng, regime: str | None = None) -> str:
    """A Bhopal-style wrong honest note: a real effect blamed on a broken gauge."""
    t = TEMPLATES[template_id]
    pool = t["misread"] if rng.random() < 0.6 else t["suspect"]
    return _fill(_pick(rng, pool), domain, instrument, regime)
