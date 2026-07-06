"""
Data models for AI decisions during scraping.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional
from datetime import datetime


class AdaptationAction(Enum):
    """Actions the AI can take to adapt scraping behavior."""
    CONTINUE = "continue"           # Keep going with current settings
    SLOW_DOWN = "slow_down"         # Increase delay between requests
    SPEED_UP = "speed_up"           # Decrease delay (if safe)
    SKIP_PATTERN = "skip_pattern"   # Skip URLs matching a pattern
    CHANGE_STRATEGY = "change_strategy"  # Switch scraping strategy
    PAUSE = "pause"                 # Pause scraping temporarily
    ABORT = "abort"                 # Stop scraping entirely


class QualityAction(Enum):
    """Actions for content based on quality assessment."""
    KEEP = "keep"               # Index content as-is
    SUMMARIZE = "summarize"     # Summarize before indexing
    EXTRACT_KEY = "extract_key" # Extract only key information
    SKIP = "skip"               # Don't index this content
    FLAG_REVIEW = "flag_review" # Flag for human review


@dataclass
class AdaptationDecision:
    """
    AI decision to adapt scraping strategy during execution.

    Made in response to observations like rate limiting,
    errors, or changing site behavior.
    """
    action: AdaptationAction = AdaptationAction.CONTINUE
    reasoning: str = ""
    confidence: float = 0.8

    # Timestamp
    decided_at: datetime = field(default_factory=datetime.now)

    # Context that triggered this decision
    trigger_url: str = ""
    trigger_status_code: int = 0
    trigger_error: Optional[str] = None

    # Action-specific parameters
    new_delay: Optional[float] = None           # For SLOW_DOWN/SPEED_UP
    skip_pattern: Optional[str] = None          # For SKIP_PATTERN
    new_strategy: Optional[str] = None          # For CHANGE_STRATEGY
    pause_duration_seconds: Optional[int] = None # For PAUSE
    abort_reason: Optional[str] = None          # For ABORT

    # Follow-up actions
    should_retry_current: bool = False
    retry_after_seconds: Optional[int] = None

    def __post_init__(self):
        """Ensure action is an enum."""
        if isinstance(self.action, str):
            self.action = AdaptationAction(self.action)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "action": self.action.value,
            "reasoning": self.reasoning,
            "confidence": self.confidence,
            "decided_at": self.decided_at.isoformat(),
            "trigger_url": self.trigger_url,
            "trigger_status_code": self.trigger_status_code,
            "new_delay": self.new_delay,
            "skip_pattern": self.skip_pattern,
            "new_strategy": self.new_strategy,
            "abort_reason": self.abort_reason,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AdaptationDecision":
        """Create from dictionary."""
        if "action" in data and isinstance(data["action"], str):
            data["action"] = AdaptationAction(data["action"])
        if "decided_at" in data and isinstance(data["decided_at"], str):
            data["decided_at"] = datetime.fromisoformat(data["decided_at"])
        return cls(**{k: v for k, v in data.items() if hasattr(cls, k) or k in cls.__dataclass_fields__})


@dataclass
class QualityDecision:
    """
    AI decision about content quality and how to handle it.
    """
    action: QualityAction = QualityAction.KEEP
    reasoning: str = ""
    confidence: float = 0.8

    # Scores (0.0 to 1.0)
    information_density: float = 0.5
    relevance: float = 0.5
    uniqueness: float = 0.5
    structure_quality: float = 0.5
    overall_score: float = 0.5

    # Content analysis
    detected_content_type: str = ""  # "documentation", "blog", "product", etc.
    key_topics: List[str] = field(default_factory=list)
    language: str = "en"

    # Issues found
    issues: List[str] = field(default_factory=list)

    # Recommendations
    suggested_improvements: List[str] = field(default_factory=list)

    def __post_init__(self):
        """Ensure action is an enum and calculate overall score."""
        if isinstance(self.action, str):
            self.action = QualityAction(self.action)
        if self.overall_score == 0.5:  # Default, recalculate
            self.overall_score = (
                self.information_density * 0.3 +
                self.relevance * 0.3 +
                self.uniqueness * 0.25 +
                self.structure_quality * 0.15
            )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "action": self.action.value,
            "reasoning": self.reasoning,
            "confidence": self.confidence,
            "information_density": self.information_density,
            "relevance": self.relevance,
            "uniqueness": self.uniqueness,
            "structure_quality": self.structure_quality,
            "overall_score": self.overall_score,
            "detected_content_type": self.detected_content_type,
            "key_topics": self.key_topics,
            "issues": self.issues,
        }


@dataclass
class PlanningDecision:
    """
    AI decision made during the planning phase.
    """
    decision_type: str  # "strategy", "scope", "chunking", "rate_limit"
    chosen_option: str
    reasoning: str
    confidence: float = 0.8

    # Alternatives considered
    alternatives: List[Dict[str, Any]] = field(default_factory=list)

    # Risk assessment
    risks: List[str] = field(default_factory=list)
    mitigations: List[str] = field(default_factory=list)

    # Context
    based_on_samples: int = 0  # Number of sample pages analyzed

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "decision_type": self.decision_type,
            "chosen_option": self.chosen_option,
            "reasoning": self.reasoning,
            "confidence": self.confidence,
            "alternatives": self.alternatives,
            "risks": self.risks,
            "mitigations": self.mitigations,
        }


@dataclass
class DecisionLog:
    """
    Log of all decisions made during a scraping operation.
    """
    plan_id: str
    decisions: List[Dict[str, Any]] = field(default_factory=list)

    def add_planning_decision(self, decision: PlanningDecision) -> None:
        """Add a planning phase decision."""
        self.decisions.append({
            "phase": "planning",
            "timestamp": datetime.now().isoformat(),
            **decision.to_dict()
        })

    def add_adaptation_decision(self, decision: AdaptationDecision) -> None:
        """Add an execution phase adaptation decision."""
        self.decisions.append({
            "phase": "execution",
            "timestamp": datetime.now().isoformat(),
            **decision.to_dict()
        })

    def add_quality_decision(self, url: str, decision: QualityDecision) -> None:
        """Add a quality assessment decision."""
        self.decisions.append({
            "phase": "quality",
            "timestamp": datetime.now().isoformat(),
            "url": url,
            **decision.to_dict()
        })

    def get_summary(self) -> Dict[str, Any]:
        """Get summary of all decisions."""
        planning = [d for d in self.decisions if d.get("phase") == "planning"]
        adaptations = [d for d in self.decisions if d.get("phase") == "execution"]
        quality = [d for d in self.decisions if d.get("phase") == "quality"]

        return {
            "total_decisions": len(self.decisions),
            "planning_decisions": len(planning),
            "adaptation_decisions": len(adaptations),
            "quality_decisions": len(quality),
            "adaptation_actions": [d.get("action") for d in adaptations],
            "quality_actions": [d.get("action") for d in quality],
        }

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "plan_id": self.plan_id,
            "decisions": self.decisions,
            "summary": self.get_summary(),
        }
