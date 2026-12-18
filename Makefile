PYTHON ?= python3
TEXTOOLS ?=
OUT ?= build
export CUDA_VISIBLE_DEVICES :=
export HF_HUB_OFFLINE := 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export PYTHONDONTWRITEBYTECODE := 1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD := 1
export SOURCE_DATE_EPOCH := 1796569800
export TZ := UTC

.PHONY: verify reproduce test example sampled controls states readout judgments packed search unfitted fusion resident citations pools masks displays paper

verify:
	sha256sum --check --strict --quiet SHA256SUMS
	@"$(PYTHON)" -IB artifact/reproduce.py
	"$(PYTHON)" -IB artifact/original_tables.py results paper/historical --check
	"$(PYTHON)" -IB artifact/supplementary_claims.py results
	"$(PYTHON)" -IB artifact/reader_tables.py results paper/reader --check
	"$(PYTHON)" -IB artifact/mechanism_tables.py results paper/mechanism --check
	"$(PYTHON)" -IB artifact/pair_order.py replay results/order.json --check paper/ordinal/order.tex
	"$(PYTHON)" -IB artifact/checkpoint_choice.py results --check paper/choice/selection.tex
	"$(PYTHON)" -IB artifact/catalog_overlap.py replay results --check paper/overlap/overlap.tex
	"$(PYTHON)" -IB artifact/training_exposure.py replay results/exposure.json --check paper/exposure/exposure.tex
	"$(PYTHON)" -IB artifact/catalog_contact.py replay results --check paper/contact/contact.tex
	"$(PYTHON)" -IB artifact/precedent_impact.py replay results --check paper/precedents/precedents.tex
	"$(PYTHON)" -IB artifact/draw_pools.py replay results --check paper/origins/origins.tex
	"$(PYTHON)" -IB artifact/draw_spans.py replay results/reuse.json --check paper/reuse/reuse.tex
	"$(PYTHON)" -IB artifact/state_readout.py replay results/readout.json --check paper/readout/readout.tex
	"$(PYTHON)" -IB artifact/label_scope.py replay results/label_scope.json --reference results --check paper/label_scope/label_scope.tex
	"$(PYTHON)" -IB artifact/packed_reader.py replay results/packed.json --check paper/packed/packed.tex
	"$(PYTHON)" -IB artifact/unfitted.py replay results/unfitted.json --check paper/unfitted/unfitted.tex
	"$(PYTHON)" -IB artifact/rank_fusion.py replay results/fusion.json --check paper/fusion/fusion.tex
	"$(PYTHON)" -IB artifact/resident_cost.py replay results/resident.json --check paper/resident/resident.tex

reproduce:
	@"$(PYTHON)" -IB artifact/reproduce.py

test:
	"$(PYTHON)" -IB -m pytest -q -p no:cacheprovider tests

example:
	@"$(PYTHON)" -IB artifact/run_pair.py --example

sampled:
	@"$(PYTHON)" -IB artifact/run_sampled.py --example

controls:
	@"$(PYTHON)" -IB artifact/run_controls.py --example

states:
	@"$(PYTHON)" -IB artifact/state_controls.py --example

readout:
	@"$(PYTHON)" -IB artifact/state_readout.py example

judgments:
	@"$(PYTHON)" -IB artifact/label_scope.py example

packed:
	@"$(PYTHON)" -IB artifact/packed_reader.py example

search:
	@"$(PYTHON)" -IB artifact/search_packed.py example

unfitted:
	@"$(PYTHON)" -IB artifact/unfitted.py example

fusion:
	@"$(PYTHON)" -IB artifact/rank_fusion.py example

resident:
	@"$(PYTHON)" -IB artifact/resident_cost.py example

citations:
	@"$(PYTHON)" -IB artifact/run_citations.py --example

pools:
	@"$(PYTHON)" -IB artifact/draw_pools.py example

masks:
	@"$(PYTHON)" -IB artifact/draw_spans.py example

# Select a fresh OUT for each run. Never overwrite the supplied displays.
displays:
	mkdir -- "$(OUT)"
	mkdir -- "$(OUT)/paper"
	"$(PYTHON)" -IB artifact/original_tables.py results "$(OUT)/paper/historical"
	"$(PYTHON)" -IB artifact/reader_tables.py results "$(OUT)/paper/reader"
	"$(PYTHON)" -IB artifact/mechanism_tables.py results "$(OUT)/paper/mechanism"
	mkdir -- "$(OUT)/paper/ordinal"
	"$(PYTHON)" -IB artifact/pair_order.py replay results/order.json --write "$(OUT)/paper/ordinal/order.tex"
	mkdir -- "$(OUT)/paper/choice"
	"$(PYTHON)" -IB artifact/checkpoint_choice.py results --write "$(OUT)/paper/choice/selection.tex"
	mkdir -- "$(OUT)/paper/overlap"
	"$(PYTHON)" -IB artifact/catalog_overlap.py replay results --write "$(OUT)/paper/overlap/overlap.tex"
	mkdir -- "$(OUT)/paper/exposure" "$(OUT)/paper/contact"
	"$(PYTHON)" -IB artifact/training_exposure.py replay results/exposure.json --write "$(OUT)/paper/exposure/exposure.tex"
	"$(PYTHON)" -IB artifact/catalog_contact.py replay results --write "$(OUT)/paper/contact/contact.tex"
	mkdir -- "$(OUT)/paper/precedents" "$(OUT)/paper/origins" "$(OUT)/paper/reuse"
	"$(PYTHON)" -IB artifact/precedent_impact.py replay results --write "$(OUT)/paper/precedents/precedents.tex"
	"$(PYTHON)" -IB artifact/draw_pools.py replay results --write "$(OUT)/paper/origins/origins.tex"
	"$(PYTHON)" -IB artifact/draw_spans.py replay results/reuse.json --write "$(OUT)/paper/reuse/reuse.tex"
	mkdir -- "$(OUT)/paper/readout"
	"$(PYTHON)" -IB artifact/state_readout.py replay results/readout.json --write "$(OUT)/paper/readout/readout.tex"
	mkdir -- "$(OUT)/paper/label_scope"
	"$(PYTHON)" -IB artifact/label_scope.py replay results/label_scope.json --reference results --write "$(OUT)/paper/label_scope/label_scope.tex"
	mkdir -- "$(OUT)/paper/packed"
	"$(PYTHON)" -IB artifact/packed_reader.py replay results/packed.json --write "$(OUT)/paper/packed/packed.tex"
	mkdir -- "$(OUT)/paper/unfitted"
	"$(PYTHON)" -IB artifact/unfitted.py replay results/unfitted.json --write "$(OUT)/paper/unfitted/unfitted.tex"
	mkdir -- "$(OUT)/paper/fusion"
	"$(PYTHON)" -IB artifact/rank_fusion.py replay results/fusion.json --write "$(OUT)/paper/fusion/fusion.tex"
	mkdir -- "$(OUT)/paper/resident"
	"$(PYTHON)" -IB artifact/resident_cost.py replay results/resident.json --write "$(OUT)/paper/resident/resident.tex"
	MPLCONFIGDIR="$(abspath $(OUT))/mpl" "$(PYTHON)" -IB artifact/paper_figures.py results "$(OUT)/paper/figures"

paper: displays
	@test -n "$(TEXTOOLS)" || { echo 'Set TEXTOOLS to the prepared tool directory (see README.md).' >&2; exit 2; }
	cp paper/*.tex paper/references.bib "$(OUT)/paper/"
	"$(PYTHON)" -IB artifact/paper_tools.py build "$(TEXTOOLS)" "$(OUT)" "$(OUT)/pdf"
