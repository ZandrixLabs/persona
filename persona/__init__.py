"""Persona: the Assistant DNA.

0.1.1. Synthetic user only so far.
The core is the genome (persona/genome.py): trait genes trained
without any LLM and without user information. The LoRA adapter is an
optional expression layer on top of it.
"""

from .bundle import LoadedDna, base_fingerprint, create_bundle, load_dna, save_dna, verify_and_load
from .errors import DnaError
from .genome import (
    FeedbackSignal,
    Genome,
    GenomeError,
    Phenotype,
    TraitTarget,
    UserInfoRejectedError,
    crossover_genomes,
    fine_tune_genome,
    inherit_genome,
    mutate_genome,
    train_genome,
)
from .dna_v2 import ArtificialDNA, DnaV2Error, FakeProvider, create_provider, register_provider
from .keys import OwnerKeys
from .memory import MemoryStore
from .phenotype_compiler import (
    BudgetAccountant,
    BudgetExceeded,
    CompileRefused,
    Gene,
    PhenotypeCompiler,
    count_tokens,
    estimate_tokens,
)
from .phenotype_compiler import Phenotype as CompiledPhenotype

__version__ = "0.1.1"

__all__ = [
    "__version__",
    "ArtificialDNA",
    "DnaV2Error",
    "FakeProvider",
    "create_provider",
    "register_provider",
    "DnaError",
    "FeedbackSignal",
    "Genome",
    "GenomeError",
    "LoadedDna",
    "MemoryStore",
    "OwnerKeys",
    "Phenotype",
    "TraitTarget",
    "UserInfoRejectedError",
    "base_fingerprint",
    "crossover_genomes",
    "create_bundle",
    "fine_tune_genome",
    "inherit_genome",
    "load_dna",
    "mutate_genome",
    "save_dna",
    "train_genome",
    "verify_and_load",
    "BudgetAccountant",
    "BudgetExceeded",
    "CompileRefused",
    "CompiledPhenotype",
    "Gene",
    "PhenotypeCompiler",
    "count_tokens",
    "estimate_tokens",
]
