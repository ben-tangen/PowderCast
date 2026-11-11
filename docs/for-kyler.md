# Yo Kyler!

I figured I would make a markdown doc cause it felt easier. But I'll lay out what the project is doing and what your role in it is.

This project is called PowderCast. Its main goal is to use machine learning to attempt to predict how much snowfall a ski resort will receive for a year, and how long it will be open for.
Me and Ben have so far been working on collecting data and training some basic models. 

We're utilizing this project for both this class and neural networks class, so the version for this class has an additional NLP layer to it to make it relevant for the class, which is what we're having you work on.
The experiment for this class is to see if incorporating Natural Language data into our dataset can help to increase the accuracy of our weather predictions. 
You can see the current dataset we use [here](https://github.com/ben-tangen/PowderCast/blob/main/data/processed/all_resort_data_combined_with_climate.csv). Essentially, for each resort, we use its locational data and historical data, combined with pre-season climate data to predict its season_snowfall_in and season_length.

Your goal is to add forecast discussion data to the dataset. Then, we'll train the models again (you're welcome to try training some too if you'd like, but we've had Ben training them so far) and see if the forecast discussion data improve's our models accuracy.
Here are a couple datasets that contain forecast discussions:

- https://mesonet.agron.iastate.edu/info/datasets/afos.html (this one should hopefully have everything)
- https://forecast.weather.gov/product.php?site=APX&issuedby=SLC&product=AFD&format=CI&version=36&glossary=0 (try this one if the other one doesn't work)

So, there are a lot of ways you could work with this data.
I would say that for each row in the [current dataset](https://github.com/ben-tangen/PowderCast/blob/main/data/processed/all_resort_data_combined_with_climate.csv), you find forecast discussions for the year that  are closest to that area (for example,  for resorts like Alta and Solitude that are near SLC, use the SLC area discussion).
Then, do some text processing techniques (like what we've done for the assignments) on a group of the forecast discussions for that year (maybe one discussion for each month, or every three months, idk), and add the processed text data to the dataset under a column called `discussion_sentiment` or something like that.
Then, theoretically, the text processing will pick up on common words like precipitation, cold, and rainfall and be able to add meaningful input to the training data.

So yeah, basically just try to find a way to incorporate those textual forecast discussions into our dataset, then we will try to use them to train the models.
Feel free to reach out if you have any questions, I know its a pretty weird setup.
Hopefully some AIs can be of some help for this task.

Heres a few other tips that I thought of:
- From skimming some of the forecast discussions, they're very long! It looks like they all have summaries at the beginning though, which could be helpful. I would suggest only parsing the summary part, in order to remove noise from the AI training.
- We used scripts to create our dataset (see the data_parsing directory in src). I would suggest maybe making a script to parse the forecast discussion stuff. So it would find the closest forecast discussion to a ski resort's area in our dataset (we have latitude and longitude for each resort), then grab a few discussions for the months leading into the season (so maybe a few from like July-October), then parse the summaries for those discussions using NLP methods and turn all the text into a general "sentiment" type of number, then add it to the existing dataset.
- I don't know how NLP works super well, but I'm assuming if we do the NLP methods to the discussions to tokenize the words and turn them into a general number, it will naturally be able to pick up on words like "snow", "cold", etc, which the model will then train on and increase its accuracy. 