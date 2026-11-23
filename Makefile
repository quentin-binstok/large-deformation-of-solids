.PHONY: all report slides

all: report slides

report:
	$(MAKE) -C report

slides:
	$(MAKE) -C slides
