"""
shared/bbsi.py
==============
Brain-Body Synchronization Index (BBSI) computation engine.

BBSI connects NeuroSync's EEG Brain-State module with StrokeRehabAI's
Computer Vision Rehabilitation module into a single 0-100 synchronization
score, showing how brain activity and physical movement align during recovery.

Note: BBSI is an engineering composite indicator for progress monitoring and
visualization; it is NOT a clinically validated diagnostic measurement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


@dataclass
class BBSIResult:
    bbsi_score: float
    brain_contribution: float
    body_contribution: float
    sync_label: str         # "GOOD SYNCHRONIZATION" | "MODERATE SYNCHRONIZATION" | "NEEDS ATTENTION"
    status_tier: str        # "Stable" | "Attention" | "Critical"
    patient_summary: str
    doctor_summary: str
    components: Dict[str, float]


def compute_bbsi(
    *,
    brain_state_score: float = 75.0,
    eeg_stability_score: float = 80.0,
    cognitive_load_score: float = 50.0,
    relaxation_score: float = 65.0,
    fatigue_indicator: float = 35.0,
    persistent_deviation_percent: float = 0.0,
    movement_quality: float = 80.0,
    rom_score: float = 80.0,
    form_accuracy: float = 82.0,
    compensation_penalty: float = 0.0,
) -> BBSIResult:
    """Compute a 0-100 Brain-Body Synchronization Index (BBSI) and explanations."""
    # Brain contribution (0-100): rewards stability, balanced state score,
    # healthy relaxation, and penalizes fatigue & persistent baseline deviation.
    overload_penalty = max(0.0, cognitive_load_score - 70.0) * 0.45
    fatigue_penalty = max(0.0, fatigue_indicator - 60.0) * 0.40
    deviation_penalty = min(30.0, persistent_deviation_percent * 1.1)

    brain_raw = (
        0.40 * float(eeg_stability_score)
        + 0.35 * float(brain_state_score)
        + 0.25 * float(relaxation_score)
        - overload_penalty
        - fatigue_penalty
        - deviation_penalty
    )
    brain_contribution = round(max(0.0, min(100.0, brain_raw)), 1)

    # Body / rehabilitation contribution (0-100): rewards quality, form, ROM,
    # and penalizes postural compensations.
    body_raw = (
        0.45 * float(movement_quality)
        + 0.35 * float(form_accuracy)
        + 0.20 * float(rom_score)
        - min(25.0, float(compensation_penalty))
    )
    body_contribution = round(max(0.0, min(100.0, body_raw)), 1)

    # Balance penalty: if brain and body diverge sharply, synchronization drops slightly.
    balance_gap = abs(brain_contribution - body_contribution)
    gap_penalty = max(0.0, (balance_gap - 12.0) * 0.22)

    bbsi_raw = 0.48 * brain_contribution + 0.52 * body_contribution - gap_penalty
    bbsi_score = round(max(0.0, min(100.0, bbsi_raw)), 1)

    if bbsi_score >= 75.0 and persistent_deviation_percent < 15.0:
        sync_label = "GOOD SYNCHRONIZATION"
        status_tier = "Stable"
        patient_summary = (
            "Your brain activity and physical movement are working well together. "
            "Your EEG stayed stable while your exercise form remained steady."
        )
    elif bbsi_score >= 58.0 and persistent_deviation_percent < 25.0:
        sync_label = "MODERATE SYNCHRONIZATION"
        status_tier = "Attention"
        patient_summary = (
            "Your brain and movement signals are mostly aligned, with mild signs of "
            "mental load, fatigue, or form variation. Keep pacing yourself with short breaks."
        )
    else:
        sync_label = "NEEDS ATTENTION"
        status_tier = "Critical"
        patient_summary = (
            "Your EEG stability or physical movement quality showed noticeable strain "
            "during this session. Consider resting and reviewing this session with your clinician."
        )

    doctor_summary = (
        f"BBSI {bbsi_score:.1f}/100 ({sync_label}): Brain contribution {brain_contribution:.1f}/100 "
        f"(EEG stability {eeg_stability_score:.1f}, cognitive load {cognitive_load_score:.1f}, "
        f"fatigue {fatigue_indicator:.1f}, persistent deviation {persistent_deviation_percent:.1f}%) "
        f"paired with Body contribution {body_contribution:.1f}/100 "
        f"(movement quality {movement_quality:.1f}%, form accuracy {form_accuracy:.1f}%, ROM score {rom_score:.1f})."
    )

    return BBSIResult(
        bbsi_score=bbsi_score,
        brain_contribution=brain_contribution,
        body_contribution=body_contribution,
        sync_label=sync_label,
        status_tier=status_tier,
        patient_summary=patient_summary,
        doctor_summary=doctor_summary,
        components={
            "brain_contribution": brain_contribution,
            "body_contribution": body_contribution,
            "balance_gap": round(balance_gap, 1),
            "eeg_stability": round(float(eeg_stability_score), 1),
            "movement_quality": round(float(movement_quality), 1),
        },
    )
