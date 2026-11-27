census_og:
	python3 run_NB.py -r data/1994_census_cleaned_train.csv -e data/1994_census_cleaned_test.csv

census_corrected:
	python3 run_NB.py -r data/1994_census_cleaned_corrected_train.csv -e data/1994_census_cleaned_corrected_test.csv

zoo:
	python3 run_NB.py -r data/zoo_train.arff -e data/zoo_test.arff

tennis:
	python3 run_NB.py -r data/tennis_train.arff -e data/tennis_test.arff