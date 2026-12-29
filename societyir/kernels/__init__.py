"""SocietyIR v1.2 Canonical Deterministic Resolution Kernels (K1..K14) & Combinators."""

from __future__ import annotations

from societyir.kernels.allocation_formula import (
    CapacityAllocationKernel,
    FormulaBudgetedKernel,
)
from societyir.kernels.auction_lob import (
    ContinuousLOBKernel,
    UniformCallAuctionKernel,
)
from societyir.kernels.balance_sheet import BalanceSheetKernel
from societyir.kernels.cross_section import CrossSectionAggregateKernel
from societyir.kernels.matching_rank_vote import (
    BilateralMatchingKernel,
    CollectiveChoiceKernel,
    ComplexContagionFlowKernel,
    FeedRankingExposureKernel,
)
from societyir.kernels.network_rewire import NetworkRewireKernel
from societyir.kernels.posted_offer import PostedOfferKernel
from societyir.kernels.protocol import (
    BoundedFixpointCombinator,
    FixpointOverflowError,
    FrozenView,
    GroupByCombinator,
    KernelRegistry,
    ParallelCombinator,
    ResolutionKernel,
    ResourceEnvelope,
    SequentialCombinator,
    WriteSkewConflictError,
    apply_plan_to_view,
    assert_int,
    hamilton_allocate,
    merge_resolution_plans,
)
from societyir.kernels.protocol_fsm import ProtocolFSMKernel
from societyir.kernels.sealed_bid import SealedBidAuctionKernel


def create_default_registry() -> KernelRegistry:
    """Create a fresh KernelRegistry pre-populated with all 14 canonical kernels (K1..K14)."""
    registry = KernelRegistry()
    for kernel in (
        FormulaBudgetedKernel(),       # K1:  std.formula_budgeted@1
        CapacityAllocationKernel(),    # K2:  std.allocate.capacity@1
        UniformCallAuctionKernel(),    # K3:  std.auction.uniform_call@1
        ContinuousLOBKernel(),         # K4:  std.lob.continuous@1
        BilateralMatchingKernel(),     # K5:  std.match.bilateral@1
        FeedRankingExposureKernel(),   # K6:  std.rank.feed_exposure@1
        CollectiveChoiceKernel(),      # K7:  std.vote.collective@1
        ComplexContagionFlowKernel(),  # K8:  std.flow.contagion@1
        SealedBidAuctionKernel(),      # K9:  std.auction.sealed_bid@1
        ProtocolFSMKernel(),           # K10: std.protocol.bargain@1
        NetworkRewireKernel(),         # K11: std.network.rewire@1
        PostedOfferKernel(),           # K12: std.match.posted_offer@1
        BalanceSheetKernel(),          # K13: std.finance.balance_sheet@1
        CrossSectionAggregateKernel(), # K14: std.aggregate.cross_section@1
    ):
        registry.register(kernel)
    return registry


build_default_registry = create_default_registry

DEFAULT_KERNEL_REGISTRY: KernelRegistry = create_default_registry()

__all__ = [
    # Protocol, Registry & Helpers
    "FrozenView",
    "ResourceEnvelope",
    "ResolutionKernel",
    "KernelRegistry",
    "WriteSkewConflictError",
    "FixpointOverflowError",
    "assert_int",
    "hamilton_allocate",
    "apply_plan_to_view",
    "merge_resolution_plans",
    # 4 Algebraic Combinators
    "SequentialCombinator",
    "ParallelCombinator",
    "GroupByCombinator",
    "BoundedFixpointCombinator",
    # 14 Canonical Resolution Kernels (K1..K14)
    "FormulaBudgetedKernel",
    "CapacityAllocationKernel",
    "UniformCallAuctionKernel",
    "ContinuousLOBKernel",
    "BilateralMatchingKernel",
    "FeedRankingExposureKernel",
    "CollectiveChoiceKernel",
    "ComplexContagionFlowKernel",
    "SealedBidAuctionKernel",
    "ProtocolFSMKernel",
    "NetworkRewireKernel",
    "PostedOfferKernel",
    "BalanceSheetKernel",
    "CrossSectionAggregateKernel",
    # Default Registry
    "DEFAULT_KERNEL_REGISTRY",
    "create_default_registry",
    "build_default_registry",
]
