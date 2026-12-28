# The ten-stage analysis. Each stage reruns only when its code, its config
# or an earlier stage changed (make tracks the files; `fraud run` also skips a
# stage whose recorded inputs are unchanged).
#
#   make DATASET=paysim            all stages
#   make DATASET=paysim stage-05   up to stage 05
#   make reproduce                 the model v3 reproduction gate on PaySim
#   make test                      the fast test suite
#
# Without make: fraud run --dataset paysim --all

DATASET ?= paysim
PYTHON  ?= python
FRAUD   ?= $(PYTHON) -m fraud.cli
STAMPS  := models/runs/$(DATASET)/.make
CONFIG  := configs/$(DATASET).yaml
SHARED  := $(wildcard src/fraud/pipeline/*.py) $(CONFIG)
STAGES  := 01_audit 02_splits 03_features 04_baselines 05_models 06_decisions \
           07_final_test 08_robustness 09_explain 10_package

.PHONY: all report reproduce test lint clean-stamps $(addprefix stage-,01 02 03 04 05 06 07 08 09 10)

all: report

$(STAMPS):
	mkdir -p $@

# stage NN depends on its module, the shared pipeline code, the config and stage NN-1.
define stage_rule
$(STAMPS)/$(1): src/fraud/stages/s$(1).py $(SHARED) $(2) | $(STAMPS)
	$(FRAUD) run --dataset $(DATASET) --stage $(firstword $(subst _, ,$(1)))
	touch $$@
stage-$(firstword $(subst _, ,$(1))): $(STAMPS)/$(1)
endef

$(eval $(call stage_rule,01_audit,))
$(eval $(call stage_rule,02_splits,$(STAMPS)/01_audit))
$(eval $(call stage_rule,03_features,$(STAMPS)/02_splits src/fraud/features.py src/fraud/generic_features.py $(wildcard src/fraud/adapters/*.py)))
$(eval $(call stage_rule,04_baselines,$(STAMPS)/03_features src/fraud/rules.py))
$(eval $(call stage_rule,05_models,$(STAMPS)/04_baselines src/fraud/tuning.py src/fraud/models.py))
$(eval $(call stage_rule,06_decisions,$(STAMPS)/05_models src/fraud/protocol.py src/fraud/calibration.py))
$(eval $(call stage_rule,07_final_test,$(STAMPS)/06_decisions))
$(eval $(call stage_rule,08_robustness,$(STAMPS)/07_final_test src/fraud/monitoring.py))
$(eval $(call stage_rule,09_explain,$(STAMPS)/08_robustness))
$(eval $(call stage_rule,10_package,$(STAMPS)/09_explain src/fraud/registry.py))

report: $(STAMPS)/10_package
	$(FRAUD) report --dataset $(DATASET)

reproduce:
	$(FRAUD) reproduce --dataset paysim

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests scripts api

clean-stamps:
	rm -rf $(STAMPS)
