"""
playbook_mapper.py
------------------
Deterministic rule engine that translates a raw NLI prediction into a
standardised contract-review decision, following playbook.yaml exactly.

No model calls happen here. Given a (hypothesis_id, NLILabel), this
module produces a fully-resolved PlaybookDecision with severity, action,
criticality, and a filled rationale string.

Public API
----------
PlaybookMapper.from_yaml(path: str) -> PlaybookMapper
PlaybookMapper.apply(prediction: NLIPrediction) -> PlaybookDecision
PlaybookMapper.apply_batch(predictions: list[NLIPrediction]) -> list[PlaybookDecision]
"""

from __future__ import annotations
from pathlib import Path
from typing import Any
import json

from statsmodels.tsa.vector_ar.output import hypothesis_test_table

from milestone_1.pipeline.types import PlaybookDecision, NLIPrediction, RiskSeverity, ReviewAction, NLILabel
import yaml


class PlaybookMapper:
    """
    Applies the deterministic playbook rules to NLI predictions.

    Attributes
    ----------
    playbook_id : str
    version     : str
    ruleset_hash : str
        SHA-256 of the raw YAML bytes — stored in RunTrace for auditability.
    _checks : dict[str, dict]
        Keyed by hypothesis_id ("H01"…"H17").
        Each value is the parsed YAML block for that check:
          { hypothesis_id, title, hypothesis_text, criticality,
            overrides (optional), rationale_templates }
    _global_defaults : dict
        label_to_status, label_to_default_decision from playbook.yaml.

    Notes
    -----
    - Resolution order for (hypothesis_id, label):
        1. checks[hypothesis_id].overrides[label]  — most specific
        2. global_defaults.label_to_default_decision[label]  — fallback
    - status is always from global_defaults.label_to_status[label].
    """

    def __init__(
        self,
        playbook_id:   str,
        version:       str,
        ruleset_hash:  str,
        checks:        dict[str, dict[str, Any]],
        global_defaults: dict[str, Any],
    ):
        self.playbook_id      = playbook_id
        self.version          = version
        self.ruleset_hash     = ruleset_hash
        self._checks          = checks
        self._global_defaults = global_defaults

    # ──────────────────────────────────────────────────────────────────────────
    # Construction
    # ──────────────────────────────────────────────────────────────────────────

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PlaybookMapper":
        """
        Parse playbook.yaml and build a PlaybookMapper instance.

        Input
        -----
        path : str | Path
            Path to playbook.yaml.

        Output
        ------
        PlaybookMapper
            Fully initialised mapper ready to call apply().

        Notes
        -----
        - Reads the file as bytes first; compute SHA-256 of those bytes
          for ruleset_hash before parsing YAML.
        - Indexes the "checks" list by hypothesis_id for O(1) lookup.
        - Raises FileNotFoundError if path does not exist.
        - Raises ValueError if a required top-level key is missing.
        """
        try:
            with open(path, 'r', encoding='utf8') as file:
                configuration_data = yaml.safe_load(file)
        except FileNotFoundError:
            print(f"Error: The file '{path}' was not found.")
        except yaml.YAMLError as exc:
            print(f"Error parsing YAML file: {exc}")

        check = dict()
        for hypothesis_id in configuration_data["checks"]:
            check[hypothesis_id["hypothesis_id"]] = hypothesis_id
        default = dict()
        for defaults in configuration_data["global_defaults"]:
            default[defaults] = configuration_data["global_defaults"][defaults]

        cls.__init__(playbook_id = configuration_data["playbook_id"], version=configuration_data["version"],
                     ruleset_hash="No ruleset Hash", checks=check, global_defaults=default)


    # ──────────────────────────────────────────────────────────────────────────
    # Application
    # ──────────────────────────────────────────────────────────────────────────

    def decisionHelper(self, label, hypothesis):
        """
        Return Severity and Action
        If the label is overriden in the hypothesis then it is returned
        Else the global defaults are set
        """

        if "overrides" in hypothesis:
            if label in hypothesis:
                severity = hypothesis["overrides"]["severity"]
                action = hypothesis["overrides"]["action"]
                return severity,action
        severity = self._global_defaults["label_to_default_decision"][label]["severity"]
        action = self._global_defaults["label_to_default_decision"][label]["action"]
        return severity,action

    def formatOutputToPrediction(self, output):
        predictionArray = []
        with open(output, 'r',encoding='utf-8') as file:
            data = json.load(file)

        for i in range(0, len(list(data["annotations"].items()))):
            if (i < 9):
                hypothesis = f"H0{i + 1}"
            else:
                hypothesis = f"H{i + 1}"
            label = list(data["annotations"].items())[0][1]["choice"]
            evidence = list(data["annotations"].items())[0][1]["spans"]
            prediction = NLIPrediction(hypothesis_id=hypothesis, predicted_label=label, supporting_evidence=evidence)
            predictionArray.append(prediction)
        return predictionArray



    def apply(self, prediction: NLIPrediction) -> PlaybookDecision:
        """
        Resolve a single NLI prediction to a PlaybookDecision.

        Input
        -----
        prediction : NLIPrediction
            Must have hypothesis_id and predicted_label populated.

        Output
        ------
        PlaybookDecision
            Fields populated:
              - hypothesis_id      : copied from prediction
              - status             : global_defaults.label_to_status[label]
                                     ("satisfied" | "conflict" | "missing")
              - severity           : from overrides if present, else global default
              - recommended_action : from overrides if present, else global default
              - criticality        : from checks[hypothesis_id].criticality
              - rationale          : template filled with {HYPOTHESIS_TITLE},
                                     {SEVERITY}, {ACTION} (required slots)
              - playbook_rule_ids  : [hypothesis_id, "global_defaults"] — or just
                                     [hypothesis_id] when override is at check level
              - negotiation_notes  : None (reserved for future milestones)
              - suggested_redline  : None (reserved for future milestones)

        Notes
        -----
        Resolution:
          label_str = prediction.predicted_label.value   # "ENTAILED" etc.
          status    = global_defaults["label_to_status"][label_str]
          check     = _checks[prediction.hypothesis_id]
          override  = check.get("overrides", {}).get(label_str)
          if override:
              severity = RiskSeverity(override["severity"])
              action   = ReviewAction(override["action"])
              rule_ids = [hypothesis_id]        # override is at check level
          else:
              default  = global_defaults["label_to_default_decision"][label_str]
              severity = RiskSeverity(default["severity"])
              action   = ReviewAction(default["action"])
              rule_ids = [hypothesis_id, "global_defaults"]

        Template filling (rationale_templates[status]):
          Replace {HYPOTHESIS_TITLE} → check["title"]
          Replace {SEVERITY}         → severity.value
          Replace {ACTION}           → action.value
          Optional slots {EVIDENCE_SUMMARY}, {TOP_CITATION}, {CONFIDENCE}
          are left as-is (empty string) when not resolvable at this layer.

        Raises KeyError if hypothesis_id is not in _checks.
        """
        hypothesis = self._checks[prediction.hypothesis_id];
        status = self._global_defaults["label_to_status"][prediction.predicted_label]
        severity,action = self.decisionHelper(prediction.predicted_label, hypothesis)
        title = hypothesis["title"]
        rationale_template = hypothesis['rationale_templates'][status]
        rationale_template.replace("{HYPOTHESIS_TITLE}", title)
        rationale_template.replace("{SEVERITY}", severity)
        rationale_template.replace("{ACTION}", action)

        return PlaybookDecision(prediction.hypothesis_id, status, severity,action,hypothesis["criticality"], rationale_template, ["NULL"])

    def apply_batch(
        self,
        predictions: list[NLIPrediction],
    ) -> list[PlaybookDecision]:
        """
        Apply the playbook to a list of predictions in order.

        Input
        -----
        predictions : list[NLIPrediction]
            Any length; typically 17 (one per hypothesis per contract).

        Output
        ------
        list[PlaybookDecision]
            Same length and order as predictions.
            Equivalent to [self.apply(p) for p in predictions].
        """
        result = []
        for p in predictions:
            playbook = self.apply(p)
            result.append(playbook)

        return result

    def outputPlaybook(self):
        raise NotImplementedError


    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _fill_rationale(
        self,
        template: str,
        title: str,
        severity: RiskSeverity,
        action: ReviewAction,
    ) -> str:
        """
        Substitute required template slots in a rationale string.

        Input
        -----
        template : str
            Raw template from playbook.yaml rationale_templates[status],
            e.g. "{HYPOTHESIS_TITLE}: ... Severity {SEVERITY}; action {ACTION}."
        title    : str   — check["title"] value
        severity : RiskSeverity
        action   : ReviewAction

        Output
        ------
        str : template with {HYPOTHESIS_TITLE}, {SEVERITY}, {ACTION} replaced.
              Optional slots ({EVIDENCE_SUMMARY}, {TOP_CITATION}, {CONFIDENCE})
              are removed (replaced with empty string).
        """
        raise NotImplementedError

    def _resolve_severity_action(
        self,
        hypothesis_id: str,
        label: NLILabel,
    ) -> tuple[RiskSeverity, ReviewAction, list[str]]:
        """
        Determine severity and action by applying override → global default chain.

        Input
        -----
        hypothesis_id : str  — "H01" … "H17"
        label         : NLILabel

        Output
        ------
        (RiskSeverity, ReviewAction, list[str])
            Tuple of (resolved severity, resolved action, rule_ids_used).
            rule_ids_used is ["hypothesis_id"] when an override was applied,
            or ["hypothesis_id", "global_defaults"] when the global default
            was used.
        """
        raise NotImplementedError