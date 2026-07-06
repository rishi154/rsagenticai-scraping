"""
Tool for scoring content quality to decide if it's worth keeping.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set
import re
import hashlib


@dataclass
class QualityScorerTool:
    """
    Scores content quality to decide if it should be kept, summarized, or skipped.

    Uses multiple heuristics to evaluate:
    - Information density
    - Content uniqueness
    - Structure quality
    - Boilerplate detection
    """

    name: str = "score_quality"
    description: str = "Score content quality and decide if it should be kept, summarized, or skipped"

    # Configuration
    min_word_count: int = 50
    max_boilerplate_ratio: float = 0.3

    # Internal state for deduplication
    _content_hashes: Set[str] = field(default_factory=set)
    _seen_paragraphs: Set[str] = field(default_factory=set)

    def execute(
        self,
        content: str,
        url: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Score content quality.

        Args:
            content: Text content to evaluate
            url: URL the content came from
            context: Optional context (expected topic, etc.)

        Returns:
            Dictionary with quality scores and decision
        """
        context = context or {}

        # Check for exact duplicate
        content_hash = hashlib.md5(content.encode()).hexdigest()
        if content_hash in self._content_hashes:
            return {
                "quality": "duplicate",
                "score": 0.0,
                "decision": "skip",
                "reasoning": "Exact duplicate of previously scraped content",
                "metrics": {"duplicate": True},
            }
        self._content_hashes.add(content_hash)

        # Calculate metrics
        metrics = self._calculate_metrics(content)

        # Check minimum requirements
        if metrics["word_count"] < self.min_word_count:
            return {
                "quality": "low",
                "score": 0.1,
                "decision": "skip",
                "reasoning": f"Content too short ({metrics['word_count']} words, minimum {self.min_word_count})",
                "metrics": metrics,
            }

        # Calculate component scores
        scores = {
            "length_score": self._score_length(metrics["word_count"]),
            "density_score": self._score_density(metrics),
            "structure_score": self._score_structure(metrics),
            "uniqueness_score": self._score_uniqueness(content),
            "boilerplate_penalty": self._score_boilerplate(content),
        }

        # Code content bonus
        if metrics.get("code_blocks", 0) > 0:
            scores["code_bonus"] = 0.15

        # Keyword relevance bonus
        if context.get("expected_keywords"):
            scores["relevance_bonus"] = self._score_relevance(
                content, context["expected_keywords"]
            )

        # Calculate final score
        positive_scores = [v for v in scores.values() if v > 0]
        penalties = [v for v in scores.values() if v < 0]

        final_score = sum(positive_scores) / max(len(positive_scores), 1)
        final_score = max(0, final_score + sum(penalties))
        final_score = min(1.0, final_score)

        # Make decision
        if final_score >= 0.7:
            decision = "keep"
            quality = "high"
        elif final_score >= 0.45:
            decision = "keep"
            quality = "medium"
        elif final_score >= 0.25:
            decision = "summarize"
            quality = "low"
        else:
            decision = "skip"
            quality = "low"

        return {
            "quality": quality,
            "score": round(final_score, 3),
            "decision": decision,
            "reasoning": self._generate_reasoning(scores, metrics),
            "metrics": metrics,
            "scores": {k: round(v, 3) for k, v in scores.items()},
        }

    def _calculate_metrics(self, content: str) -> Dict[str, Any]:
        """Calculate content metrics."""
        words = content.split()
        sentences = re.findall(r"[.!?]+", content)
        paragraphs = re.split(r"\n\n+", content)

        # Unique words
        unique_words = set(word.lower().strip(".,!?;:\"'()[]") for word in words)

        return {
            "word_count": len(words),
            "char_count": len(content),
            "sentence_count": len(sentences),
            "paragraph_count": len(paragraphs),
            "unique_word_count": len(unique_words),
            "avg_word_length": sum(len(w) for w in words) / max(len(words), 1),
            "avg_sentence_length": len(words) / max(len(sentences), 1),
            "code_blocks": len(re.findall(r"```|<pre|<code", content, re.IGNORECASE)),
            "list_items": len(re.findall(r"^[\s]*[-*•]\s", content, re.MULTILINE)),
            "headers": len(re.findall(r"^#{1,6}\s|<h[1-6]", content, re.MULTILINE | re.IGNORECASE)),
        }

    def _score_length(self, word_count: int) -> float:
        """Score based on content length."""
        if word_count < 100:
            return 0.2
        elif word_count < 300:
            return 0.4
        elif word_count < 500:
            return 0.6
        elif word_count < 1500:
            return 0.8
        elif word_count < 3000:
            return 1.0
        else:
            # Very long content might be too verbose
            return 0.9

    def _score_density(self, metrics: Dict[str, Any]) -> float:
        """Score information density."""
        if metrics["word_count"] == 0:
            return 0.0

        # Unique word ratio
        unique_ratio = metrics["unique_word_count"] / metrics["word_count"]

        # Sentence complexity
        avg_sentence_len = metrics["avg_sentence_length"]
        sentence_score = 1.0 if 10 <= avg_sentence_len <= 25 else 0.7

        # Combined density score
        return (unique_ratio * 0.6 + sentence_score * 0.4)

    def _score_structure(self, metrics: Dict[str, Any]) -> float:
        """Score content structure quality."""
        structure_score = 0.5  # Base score

        # Headers indicate good structure
        if metrics.get("headers", 0) > 0:
            structure_score += 0.2

        # Multiple paragraphs
        if metrics.get("paragraph_count", 0) > 3:
            structure_score += 0.15

        # Lists indicate organized content
        if metrics.get("list_items", 0) > 0:
            structure_score += 0.1

        # Code blocks for technical content
        if metrics.get("code_blocks", 0) > 0:
            structure_score += 0.1

        return min(1.0, structure_score)

    def _score_uniqueness(self, content: str) -> float:
        """Score content uniqueness by checking for repeated paragraphs."""
        paragraphs = [p.strip() for p in re.split(r"\n\n+", content) if p.strip()]

        if not paragraphs:
            return 0.5

        new_paragraphs = 0
        for para in paragraphs:
            # Normalize paragraph
            para_normalized = re.sub(r"\s+", " ", para.lower()[:200])
            para_hash = hashlib.md5(para_normalized.encode()).hexdigest()

            if para_hash not in self._seen_paragraphs:
                self._seen_paragraphs.add(para_hash)
                new_paragraphs += 1

        uniqueness_ratio = new_paragraphs / len(paragraphs)
        return uniqueness_ratio

    def _score_boilerplate(self, content: str) -> float:
        """Calculate boilerplate penalty (negative score)."""
        boilerplate_patterns = [
            r"cookie\s*(policy|consent|notice)",
            r"privacy\s*policy",
            r"terms\s*(of|and)\s*(service|use)",
            r"subscribe\s*to\s*(our|the)\s*newsletter",
            r"follow\s*us\s*on\s*(twitter|facebook|linkedin)",
            r"all\s*rights\s*reserved",
            r"copyright\s*©?\s*\d{4}",
            r"sign\s*(up|in)\s*(for|to)",
            r"create\s*(an)?\s*account",
            r"forgot\s*(your)?\s*password",
            r"share\s*this\s*(post|article|page)",
            r"related\s*(posts|articles|content)",
            r"leave\s*a\s*(comment|reply)",
            r"powered\s*by",
        ]

        content_lower = content.lower()
        matches = sum(1 for p in boilerplate_patterns if re.search(p, content_lower))

        # Calculate penalty based on match count and content length
        words = len(content.split())
        if words < 200:
            # Short content is more affected by boilerplate
            penalty = -0.15 * matches
        else:
            penalty = -0.08 * matches

        return max(-0.5, penalty)  # Cap penalty

    def _score_relevance(self, content: str, keywords: List[str]) -> float:
        """Score relevance to expected keywords."""
        content_lower = content.lower()
        matches = sum(1 for kw in keywords if kw.lower() in content_lower)

        if not keywords:
            return 0.0

        relevance = matches / len(keywords)
        return min(0.2, relevance * 0.3)  # Max bonus of 0.2

    def _generate_reasoning(
        self, scores: Dict[str, float], metrics: Dict[str, Any]
    ) -> str:
        """Generate human-readable reasoning for the score."""
        reasons = []

        # Length
        word_count = metrics.get("word_count", 0)
        if word_count < 200:
            reasons.append(f"Short content ({word_count} words)")
        elif word_count > 1000:
            reasons.append(f"Substantial content ({word_count} words)")

        # Density
        if scores.get("density_score", 0) > 0.6:
            reasons.append("Good information density")
        elif scores.get("density_score", 0) < 0.4:
            reasons.append("Low information density")

        # Structure
        if scores.get("structure_score", 0) > 0.7:
            reasons.append("Well-structured content")

        # Code
        if scores.get("code_bonus", 0) > 0:
            reasons.append("Contains code examples")

        # Boilerplate
        if scores.get("boilerplate_penalty", 0) < -0.2:
            reasons.append("Contains significant boilerplate")

        # Uniqueness
        if scores.get("uniqueness_score", 0) < 0.5:
            reasons.append("Some content appears duplicated")

        return "; ".join(reasons) if reasons else "Standard content"

    def reset_deduplication(self) -> None:
        """Reset deduplication state for new scraping session."""
        self._content_hashes.clear()
        self._seen_paragraphs.clear()
