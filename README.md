# Credit Default Risk Dashboard

## 1. Overview
This app is a credit default risk calculator designed to take four main factors of a borrowers profile and output a default risk score based on those adjustable variables. Since real-world lenders calculate default predictions by analyzing a holistic borrower profile, the model I designed is a simplified tool that lets users adjust only the following datapoints: recent payment status, credit limit, most recent payment amount, and most recent bill amount. The model itself was trained on the 33 borrower features included in the dataset, but the tool holds 29 of them constant at the typical value from the training data, such as median age and most common education and marital categories. The score from this model answers the question of how risky is a borrower with the specific payment behavior selected by the user, if they are otherwise a typical borrower. That said, it must be understood that this borrower assessment is not a full credit assessment and is mainly useful for understanding how recent payment behavior is associated with a borrowers risk potential. The score is not a true probability of default, rather a relative risk score.
This project is designed for users(and myself) to experiment with basic factors of a borrowers payment behavior to understand how it relates to their default risk potential. It is a demonstration of how a model can be trained and evaluated using a data sample from real-world borrowers to illustrate a simplified version of how lenders use data to estimate default risk.

## 2. Data
The data used in training this model is a collection of credit card client profiles in Taiwan uploaded on Hugging Face by imodels under the title imodels/credit-card. It includes 24,000 borrower profiles with 33 features, including demographic stats like age, sex, marital status, and education, as well as financial history like credit limit, bill amounts, and payment status. The 34th column is the target column labeled default.payment.next.month which records whether the borrower defaulted the following month, in which values of 1 signal a defaulted borrower, and 0 signal no default. The payment status columns range from -2 to 8, with higher values indicating longer delays of payment. The dataset's authors preprocessed factors like, education, and marriage by one-hot encoding them using values of 0 to 1 similar to the target column. For the app itself, I took common values like median age and most common demographic factors to create a typical borrower profile as is mentioned above. The dataset conveys about 22% of the borrowers in the collection defaulted. I split the data 80/20, using 80% of it for training and 20% for testing, and each portion was stratified to preserve the original 22% default rate so as to ensure the results are representative. 


## 3. Model & Results
I built this tool using a logistic regression model from scikit-learn which I trained myself using the imodels dataset. I struggled finding a pre-trained credit default model on Hugging face that would fit the dataset I chose. The one I found by Mey1313 expected an input of 23 columns rather than the 33 from Imodels. I consulted with Claude to see if I could still adapt the Mey1313 model to my data set regardless of the structural difference, and it said, given the models documented input columns, it would possibly produce an error or misread the columns entirely which would have skewed my results. I decided this was a good opportunity to train one myself while learning a bit more about trained vs pre-trained models and guaranteeing compatibility between the data and the app. I chose logistic regression becuase it is well suited for projects of this scale, it works well with tabular data, and trains in seconds with datasets of this size. 
before training the model, I standardized all 33 features with StandardScaler to rescale each column to a comparable range. This ensured variables like age and bill amounts weren't competing unfairly in training given the ranges of the values differed tremendously(bill amounts being in the thousands while age stayed relatively low). The scaler was fitted first on the training data only, then applied to the test data so no information was leaked into training. Because only about 22% of borrowers defaulted, I also decided to set the class weights to balanced, which amplified the counting of defaulters during training. Since the percentage of defaulters was so low, the model could've scored relatively well even if it mostly ignored the defaults.
By balancing the class weights I was able to make each defaulter count 3.5 times more during training so that the model pays more attention to them. This led to a raise in the recall rate, increasing the share of real defaulters caught from 0.23 to 0.62, while keeping AUC at 0.71. This means the model did equally well at ranking riskier defaults above safer ones, while effectively lowering the cutoff, so more borrowers were flagged. There was a noticeable trade-off in the models accuracy since it dropped from 80% to 69%, but did better at flagging riskier profiles. From a lenders perspective, we could assume this would be a worthy tradeoff because flagging someone who is likely to pay is less harmful than missing someone who wouldn't pay on time. This in turn jacked the prediction scores higher than the true default rates, which means the relative risk score is biased toward grading profiles more harshly than an actual credit assessment protocol would. 

Final performance: The model performed relatively well on the test set of the data, achieving a 69% rate of accuracy, an AUC of .71, and a recall of .62, meaning the model did reasonably well at ranking risky borrowers above safer ones and caught 62% of defaulters. This was all done in one pass through, and the recall increased from .23 to .62 with a slight adjsutment of the class weights. If we compare that to a model that always precited no defaults, it would reach a 78% accuracy rate while catching no risky borrowers, which is why I focused on improving the recall rate and holding a steady AUC instead of optimizing for accuracy alone.
By examining the models weights I discovered the most recent payment status was the strongest predictor of default, followed by payment amounts, credit limit, and bill amounts. This is what guided my decision in choosing these as the four adjustable inputs in the app for the user.
The app did a good job at matching the notebook using the presets for a typical borrower. I tested it using one low risk borrow who paid in full with a high credit limit and it scored about 33%, while a high-risk borrower that was three months late with no recent payment scored 80%. Both results roughly matched what the model would produce in the notebook independent from the app.
Limitations: As mentioned before, the results came from an 80/20 split of the data, meaning the scores are estimates based on a relatively small data set, and the scores indicate a relative risk percentage rather than a true probability rate that would come from a holistic credit profile analysis.

## 4. The App
I built the app with Streamlit and loaded the trained model, the scaler, and the typical borrower profile from saved joblib files, so nothing is retrained when the app runs. The layout is a one page dashboard with a title, four inputs, and a Predict button. The inputs are a dropdown for most recent payment status and three sliders for credit limit, most recent payment amount, and most recent bill amount. The other 29 features are held at typical values from the training data. When the user clicks Predict, the app copies this typical borrower, replaces the four values with the user's choices, and runs the model. The output displayed is the result as a percentage risk score with a progress bar and a note that stating its a relative risk score, not a true probability of default.


## 5. How to Run
1. Clone the repository:
https://github.com/dpetitns696/credit-default-dashboard.git
2. Move into the project folder:
   cd credit-default-website
3. Create a virtual environment:
   python3 -m venv .venv
4. Activate it (mac):
   source .venv/bin/activate
   On Windows: .venv\Scripts\activate
5. Install the libraries:
   pip install -r requirements.txt
6. Start the app:
   streamlit run app.py
7. Open the local address that Streamlit prints in the terminal.

## 6. Limitations and Ethics
- Only four of the 33 features are adjustable, so the app cannot show how age, longer payment history, or other factors would change a score.
- The data comes from credit card clients in Taiwan during one period, so the results may not apply to other populations or times.
- The model uses sex, education, marital status, and age. Real lenders are legally restricted from using some of these in many places, so this project is a demonstration, not a tool for real lending decisions.
- The model is a simple logistic regression. A neural network or tree-based model could be compared in future work.

## 7. Files
- app.py, requirements.txt, the saved .joblib files, and the training notebook, each with one line on its role.