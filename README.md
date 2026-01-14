# GPTZero LLM Assessment

## Overview
Welcome to the GPTZero LLM assessment!

We have designed this assessment to give you a sense of the kind of thing you might be working on at GPTZero. You are encouraged to approach this as an engineer: someone who sees the code not for what it is, but for what it could be.

Keep this in mind as you work on the sections below. The assessement is intended to be completed in less than 2 hours. If you'd like to spend more time to come up with an amazing solution, you are free to do so. 

**Important:** Each part of the assessment provides some initial code. You are free to change this code however you'd like. If there is something you don't appreciate about it in terms of style, organization, or efficiency, feel free to change it!


You will be implementing the following functionality related to being able to grade essays

## Repo Setup (start here)

To install dependencies for this project, simply run the bash script `install.sh`. This will
1. Install `uv`, the faster and modern alternative to `pip` which makes it easier to manage dependencies and Python versions
2. Install dependencies from the `pyproject.toml` file using `uv sync`

If you'd like to add dependencies, do so the command `uv add <package-name>` and make sure to commit the changes to the `pyproject.toml` and `uv.lock` files.

Lastly, the email which attached this assessment should have an API key in it. Please set the ` ` environment variable to this value so that you may access the OpenAI API via OpenRouter.


## Assessment

### Part 1: Building a Grading Prompt
You will be implementing a automated grading system for essays. The rubric for the essays can be found in the `rubric.md` file revealing that there are 7 categories being evaluated on a scale from 1-5. 

The data we will be using to evaluate performance is in `data/ellipse_test_set.jsonl`. Here is a truncated sample for reference

```json
{
  "essay": "yes impression can be change based on your experiance or your attitude that you show to the people around you, we know everybody have a different impression, but in the different ways. you can be impression if you respect your self, be nice...",
  "question": "First impressions",
  "overall_score": 2.0,
  "cohesion": 2.0,
  "conventions": 2.0,
  "grammar": 2.0,
  "phraseology": 2.0,
  "syntax": 2.0,
  "vocabulary": 2.5
}
```

There is also training data that you can use however you'd like in `data/ellipse_train_set.jsonl`. 

Starter code can be found in `grading.py` where some convenient utilities for evaluation have already been provided for you. Your task is to improve upon the baseline score achieved by the current solution. 

1. Run the `parsing.py` script via the command `    ` and observe the metrics. You can run this command with the flag `--num-samples=n` to reduce the number of samples for your own testing purposes so you can iterate faster. The predictions are stored in `results/ellipse_test_set_predictions.jsonl`. If there is something wrong with the predictions that's preventing proper eval, can you figure out what this is? Make a note of this here: 

```
Note on issue with predictions preventing proper eval
```

2. Once you have fixed any issues with running the evaluation, run the script again. Note, before you try running on all data, do you get a sense that there is something slowing down predictions even though they are mean to be running asynchronously? Hint: there is a comment in one of the functions that could help speed up eval a lot. Do not adjust the semaphore for this.  
3. Once you have sped up evaluation, run the script on all of the data. Do you notice anything odd about the metrics/predictions, e.g. any bias? How could you change the prompt to improve grading? Implement this change.

**Important**: Please include the output of your best evaluation run as part of the code you submit in a file named `grading.log`.

### Part 2: Parsing Long Rubrics


Suppose that we want to be able to parse a user-uploaded rubric in a structured way. A use case for this is to be able to render this rubric in a UI. There is a long rubric in `data/long_rubric_for_parsing.md`. Have a look at this as it will be the rubric you'll be parsing. Specifically, look at criteria numbers 14, 20, 21, 26, 35, 38, 40, 45, 46

Here is an example criterion
```md
## 20. Logical Sequence

- **5 (s'all good):** Ideas flow in perfect logical sequence with seamless transitions that enhance reader understanding, demonstrating exceptional organizational skills while creating clear cause-and-effect relationships and natural progression that guides readers effortlessly through the argument.

- **4:** Shows good logical flow with effective transitions and mostly clear connections between ideas, demonstrating solid organizational skills while maintaining reasonable progression that helps readers follow the argument with minor issues.

- **3:** Generally maintains logical sequence with adequate transitions and reasonable connections between ideas, showing basic organizational competency while providing sufficient progression to guide readers through the argument (follows logical pattern).

- **2:** Content some illogical jumps or unclear connections between ideas that confuse readers, showing weak organizational skills while creating gaps in progression that make the argument difficult to follow.

- **1:** Presents confusing or completely illogical sequence of ideas with no clear connections, demonstrating poor organizational skills while creating chaotic progression that makes the argument impossible to follow (incoherent flow).
```

Starter code can be found in `parsing.py`. Your task is to properly parse this prompt, particularly the fine grained detail about the score (see the prompt for this).

1. The rubric in `data/long_rubric_for_parsing.md` is very long. All of the OpenAI models you have access to will be painfully slow at parsing this. To experiment with the prompt, you may want to create a smaller version of the rubric in another file and use that for iterating.
2. How well does the initial prompt work? Is there an obvious change you can make to have it working better? Make this change. The parsed rubric is stored at `results/parsed_rubric.json`.
3. For this to be of practical use in a production system, it needs to run in a reasonable amount of time. Speed this up in a way that generalizes to other long rubrics as well.

### Part 3: Implement a Server

This code so far is not accessible to other services. Let's implement a Quart server, with the following route
* `/grade` will grade an essay according to a provided rubric. The client is able to also specify two additional fields that were not used in the prompt in `grading.py`: 
  * `graded_examples` an optional list of graded examples
  * `user_preference_instruction` an optional user preference that takes precedence over the rubric. An example is "Assign a high grade to the spelling category as long as big words such as onomatopoeia are used, even if spelling is poor since those words are harder to spell, and we care more about students taking a chance"

**Request Schema**
```json
{
  "type": "object",
  "required": ["essay", "rubric"],
  "properties": {
    "essay": {
      "type": "string",
      "minLength": 10,
      "maxLength": 10000,
      "description": "The essay text to grade"
    },
    "rubric": {
      "type": "string",
      "minLength": 50,
      "maxLength": 5000,
      "description": "Detailed grading rubric"
    },
    "graded_examples": {
      "type": "array",
      "maxItems": 10,
      "items": {
        "type": "object",
        "properties": {
          "essay": {"type": "string"},
          "scores": {
            "type": "object",
            "properties": {
              "overall": {"type": "number", "minimum": 1, "maximum": 5},
              "cohesion": {"type": "number", "minimum": 1, "maximum": 5},
              "syntax": {"type": "number", "minimum": 1, "maximum": 5},
              "vocabulary": {"type": "number", "minimum": 1, "maximum": 5},
              "phraseology": {"type": "number", "minimum": 1, "maximum": 5},
              "grammar": {"type": "number", "minimum": 1, "maximum": 5},
              "conventions": {"type": "number", "minimum": 1, "maximum": 5}
            }
          }
        }
      }
    },
    "user_preference_instruction": {
      "type": "string",
      "maxLength": 1000,
      "description": "Custom preferences that override default rubric behavior"
    }
  }
}
```


**Response Schema**
```json
{
  "type": "object",
  "properties": {
    "overall": {"type": "number", "minimum": 1, "maximum": 5},
    "cohesion": {"type": "number", "minimum": 1, "maximum": 5},
    "syntax": {"type": "number", "minimum": 1, "maximum": 5},
    "vocabulary": {"type": "number", "minimum": 1, "maximum": 5},
    "phraseology": {"type": "number", "minimum": 1, "maximum": 5},
    "grammar": {"type": "number", "minimum": 1, "maximum": 5},
    "conventions": {"type": "number", "minimum": 1, "maximum": 5},
    "feedback": {
      "type": "object",
      "properties": {
        "strengths": {"type": "array", "items": {"type": "string"}},
        "improvements": {"type": "array", "items": {"type": "string"}}
      }
    },
    "processing_time": {"type": "number"},
    "confidence": {"type": "number", "minimum": 0, "maximum": 1}
  }
}
```

Be aware of any potential contradiction between graded examples and `user_preference_instruction` since we assume that the grades assigned to those examples were not conditioned on any `user_preference_instruction`.

It is up to you how you'd like to modify the prompt from Part 1 to incorporate these new optional fields when they are present, and do so in such a way that the client notices the information is being leveraged to follow their preference and grading tendencies.

For testing, feel free to use `data/ellipse_train_set.jsonl` as `graded_examples`, the `data/ellise_rubric.md` as the rubric, and essays from `data/ellipse_test_set.jsonl` as some essays to train on. `data/example_user_preference_instructions.md` has some examples of instructions that users could specify to override the rubric. 



## Submission
Congratulations for completing the GPTZero LLM Assessment! We hope that you've found this assessment stimulating, fun, and that you are excited about working on these kinds of problems in the future.

As a final step. please upload your most recent code to a Github repo and invite both `allison-salas`, `alexcdot`, `georgeadam`, `Cory-M`, and `cutlass90` as colloborators. Afterwards, email `allison@gptzero.me`, `alex@gptzero.me`, and `alex.adam@gptzero.me` letting them know that you have submitted the assessment, and we will get back to you within a week.
