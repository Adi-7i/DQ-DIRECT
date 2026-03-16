"""
Phase 4 Step 4 Orchestrator Pipeline.
Coordinates the Deep Reasoning, Synthesis, and Diagram Decision layers.
"""
import structlog

from app.integrations.model_router import ModelRouter
from app.schemas.document_analysis import DocumentAnalysisContext
from app.schemas.research_report import ResearchIntelligenceResult
from app.services.documents.analysis.deep_reasoning import DeepReasoningService
from app.services.documents.analysis.diagram_decision import DiagramDecisionService
from app.services.documents.analysis.research_synthesis import ResearchSynthesisService

logger = structlog.get_logger()


class ResearchReportService:
    """
    Central pipeline orchestrator for transitioning from Step 3 contextual evidence
    into Step 4 final publication-grade reports.
    """

    def __init__(self, model_router: ModelRouter) -> None:
        self.reasoner = DeepReasoningService(model_router)
        self.synthesizer = ResearchSynthesisService(model_router)
        self.diagram_decider = DiagramDecisionService(model_router)

    async def execute(self, context: DocumentAnalysisContext, query: str) -> ResearchIntelligenceResult:
        """
        Runs the straight-line execution pipeline over the generated Step 3 context.
        """
        logger.info("research_report_pipeline_start", query=query)

        # 1. Deep Reasoning (Pass 1 & Refinement Pass)
        reasoning_out = await self.reasoner.reason(context.merged_context, query)
        logger.debug("deep_reasoning_complete", pass_1_anchors=len(reasoning_out.initial_pass.evidence_anchors))

        # 2. Synthesis (Academic Report Mapping)
        final_report = await self.synthesizer.synthesize(reasoning_out, query)
        logger.debug("research_synthesis_complete")

        # 3. Diagram Decision (Optional Enhancement Check)
        diagram_decision = await self.diagram_decider.decide_diagram(final_report)
        logger.debug("diagram_decision_complete", should_generate=diagram_decision.should_generate)

        return ResearchIntelligenceResult(
            reasoning_output=reasoning_out,
            final_report=final_report,
            diagram=diagram_decision,
            confidence=context.confidence
        )
