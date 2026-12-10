"""Build skills from A1's existing resources: tool modules and know-how documents.

Nothing is lost in the conversion: a tool-module skill lists every function
with a one-line summary, and the full schema of each function is a section the
agent can load on its own. Long know-how documents are split at their ``##``
headings in the same way.

Command line, to inspect or hand-edit the generated skills:

    python -m biomni.skills.convert --out skills_generated/
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from biomni.skills.registry import Skill, slugify

# One line per built-in Biomni tool module. Skill descriptions are what the
# model reads to decide what to load, so they say what the module is *for*.
MODULE_BLURBS = {
    "biomni.tool.literature": "Search and fetch scientific literature: PubMed, arXiv, Google Scholar, web search, supplementary files by DOI.",
    "biomni.tool.biochemistry": "Analyze biochemical assays: enzyme and protease kinetics, circular dichroism, ITC binding, RNA secondary structure.",
    "biomni.tool.bioimaging": "Medical and microscopy image processing: segmentation (nnU-Net), registration, modality handling, visualization.",
    "biomni.tool.bioengineering": "Bioengineering analyses: cell migration, CRISPR-Cas9 editing simulation, calcium imaging, drug release kinetics, myofibers.",
    "biomni.tool.biophysics": "Biophysics: protein disorder prediction, cell morphology and cytoskeleton, tissue deformation and flow.",
    "biomni.tool.glycoengineering": "Glycosylation: N-glycosylation motifs, O-glycosylation hotspots, glycoengineering resources.",
    "biomni.tool.cancer_biology": "Cancer biology: DNA damage response networks, senescence and apoptosis, somatic mutations, structural variants, NMF of expression.",
    "biomni.tool.cell_biology": "Cell biology assays: cell cycle phases from microscopy, motility clustering, FACS sorting, flow cytometry, mitochondria.",
    "biomni.tool.molecular_biology": "Molecular biology: ORFs, plasmid annotation and sequences, gene coding sequences, alignment, primers, cloning design.",
    "biomni.tool.genetics": "Genetics: coordinate liftover, fine-mapping, CRISPR editing outcomes, population-genetic simulation.",
    "biomni.tool.genomics": "Genomics and single-cell: cell-type annotation, scVI/Harmony/UCE embeddings, scRNA-seq processing, gene set enrichment.",
    "biomni.tool.immunology": "Immunology: ATAC-seq differential accessibility, immune cell isolation and tracking, cytokines, growth curves.",
    "biomni.tool.microbiology": "Microbiology: bacterial genome annotation, colony and CFU counting, growth, anaerobic digestion, speciation assays.",
    "biomni.tool.pathology": "Pathology: histology quantification, vessel geometry, luminescence and calcium assays, nerve fibers.",
    "biomni.tool.pharmacology": "Pharmacology and drug discovery: docking (DiffDock, AutoDock Vina), ADMET prediction, drug repurposing, binding sites.",
    "biomni.tool.physiology": "Physiology: 3D reconstruction from MRI, auditory responses, ciliary beat, colocalization, circadian (cosinor) analysis.",
    "biomni.tool.synthetic_biology": "Synthetic biology: genome engineering for delivery, growth rates, barcode sequencing, bifurcation, SBML network models.",
    "biomni.tool.systems_biology": "Systems biology: flux balance analysis, metabolic and signaling network simulation, protein structure comparison.",
    "biomni.tool.support_tools": "Support utilities: read a function's source code, download Synapse data.",
    "biomni.tool.database": "Query biological databases by natural language or parameters: UniProt, AlphaFold, InterPro, PDB, Ensembl, ClinVar, GWAS, KEGG, and more.",
    "biomni.tool.lab_automation": "Lab automation with PyLabRobot: test scripts, liquid handling and material documentation.",
    "biomni.tool.protocols": "Lab protocols: search protocols.io, protocol details, local protocol library.",
}

# The REPL tool is the execution environment itself, not something to look up.
SKIP_TOOLS = {"run_python_repl"}

_SPLIT_AT = 6000


def _first_sentence(text: str, limit: int = 160) -> str:
    text = " ".join((text or "").split())
    m = re.match(r"(.+?[.!?])(\s|$)", text)
    s = m.group(1) if m else text
    return s if len(s) <= limit else s[: limit - 1].rstrip() + "…"


def _signature(fn: dict, typed: bool = False) -> str:
    parts = []
    for p in fn.get("required_parameters", []) or []:
        parts.append(f"{p['name']}: {p.get('type', 'Any')}" if typed else p["name"])
    for p in fn.get("optional_parameters", []) or []:
        default = p.get("default")
        if typed:
            parts.append(f"{p['name']}: {p.get('type', 'Any')} = {default!r}")
        else:
            parts.append(f"{p['name']}={default!r}")
    return f"{fn['name']}({', '.join(parts)})"


def _function_doc(fn: dict, module: str, custom: bool) -> str:
    lines = [f"### {fn['name']}", ""]
    if custom:
        lines.append("Already defined in the Python namespace; call it directly.")
    else:
        lines.append(f"`from {module} import {fn['name']}`")
    lines += ["", f"`{_signature(fn, typed=True)}`", "", fn.get("description", "").strip(), ""]
    for kind in ("required_parameters", "optional_parameters"):
        params = fn.get(kind) or []
        if params:
            lines.append("Required parameters:" if kind == "required_parameters" else "Optional parameters:")
            for p in params:
                d = f" (default {p.get('default')!r})" if kind == "optional_parameters" else ""
                lines.append(f"- `{p['name']}` ({p.get('type', 'Any')}){d}: {p.get('description', '')}")
            lines.append("")
    return "\n".join(lines).strip() + "\n"


def skill_name_for_module(module: str) -> str:
    short = module.rsplit(".", 1)[-1]
    prefix = "tools" if module.startswith("biomni.tool.") else "custom-tools"
    return slugify(f"{prefix}-{short}")


def skills_from_tool_modules(module2api: dict, custom_names: set[str] | None = None) -> list[Skill]:
    """One skill per tool module: an index of functions plus one section per function."""
    custom_names = custom_names or set()
    skills = []
    for module, functions in module2api.items():
        functions = [f for f in functions if f.get("name") not in SKIP_TOOLS]
        if not functions:
            continue
        is_custom = all(f["name"] in custom_names for f in functions) or not module.startswith("biomni.tool.")
        names = [f["name"] for f in functions]
        blurb = MODULE_BLURBS.get(module) or (
            "Custom tools added to this agent." if is_custom else f"Functions from {module}."
        )
        description = f"{blurb} Functions: {', '.join(names)}."
        if is_custom:
            header = "These functions are already defined in the Python namespace. Call them directly; do not import them."
        else:
            header = f"Import what you need, e.g. `from {module} import {names[0]}`."
        index = "\n".join(f"- `{_signature(f)}`: {_first_sentence(f.get('description', ''))}" for f in functions)
        body = f"{blurb}\n\n{header}\n\n## Functions\n\n{index}\n"
        sections = {f["name"]: _function_doc(f, module, f["name"] in custom_names or is_custom) for f in functions}
        skills.append(
            Skill(name=skill_name_for_module(module), description=description[:1024], body=body,
                  sections=sections, source=f"module:{module}")
        )
    return skills


def _split_markdown(text: str) -> tuple[str, dict[str, str]]:
    """Split long markdown at '## ' headings into (intro, {section-slug: text})."""
    if len(text) <= _SPLIT_AT:
        return text, {}
    chunks = re.split(r"(?m)^(?=## )", text)
    intro, sections = chunks[0], {}
    for chunk in chunks[1:]:
        title = chunk.splitlines()[0][3:].strip()
        key = slugify(title)
        while key in sections:
            key += "-2"
        sections[key] = chunk
    toc = "\n".join(f"- {k}: {chunk.splitlines()[0][3:].strip()}" for k, chunk in sections.items())
    return f"{intro.strip()}\n\n## Sections\n\n{toc}\n", sections


def skills_from_know_how(documents: dict) -> list[Skill]:
    """One skill per know-how document (KnowHowLoader.documents)."""
    skills = []
    for doc_id, doc in documents.items():
        content = doc.get("content_without_metadata") or doc.get("content") or ""
        body, sections = _split_markdown(content)
        desc = " ".join(str(doc.get("description") or doc.get("name") or doc_id).split())
        from biomni.skills.notes import BACKGROUND_HEADER

        # Framed as background, not as steps (see biomni.skills.notes).
        skills.append(
            Skill(name=slugify(f"know-how-{doc_id}"), description=f"Know-how: {desc}"[:1024],
                  body=f"{BACKGROUND_HEADER}\n\n{body}", sections=sections, source=f"know_how:{doc_id}")
        )
    return skills


def main(argv=None):
    ap = argparse.ArgumentParser(description="Write Biomni's tool modules and know-how documents as skill folders.")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    from biomni.know_how import KnowHowLoader
    from biomni.utils import read_module2api

    skills = skills_from_tool_modules(read_module2api()) + skills_from_know_how(KnowHowLoader().documents)
    for s in skills:
        s.write(Path(args.out))
    print(f"Wrote {len(skills)} skills to {args.out}")


if __name__ == "__main__":
    main()
