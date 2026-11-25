.PHONY: report

report:
	latexmk -lualatex -shell-escape -Werror -silent main.tex
	latexmk -c main.tex
	rm -f main.bbl
	rm -f main.bbl-SAVE-ERROR
	mv main.pdf Quentin_Binstok_GDEF_report.pdf
