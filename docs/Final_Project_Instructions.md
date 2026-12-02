# RL Final Project — Instructions & Policies

**Fall 2026**

*Read this document before selecting a project.*

## Tentative Project Timeline

*These dates are tentative. Final dates and any updates will be posted in Canvas.*

| Milestone | Tentative Date |
|---|---|
| Project Selection / Enter Names in Workbook | October 12, 2026 |
| Project Proposal / Approval | October 28, 2026 |
| Final Project Presentations | November 30 & December 2, 2026 |
| Final Report + Code | December 10, 2026 |

> **Project goal:** Reproduce a course-sized result from a real RL paper, then design and analyze one meaningful extension. The emphasis is on understanding, prediction, experimental reasoning, verification, and interpretation — not simply generating code.

---

## 1. Project Overview

Your team will:

- Understand the problem and the main RL method well enough to explain them clearly.
- Reproduce a course-sized version of one core result or experiment.
- Design one meaningful extension, make a prediction before running it, and analyze what happens.
- Communicate the work through a short proposal, an IEEE-style report, code, and a final presentation.

**Teams:** up to 2 students.

**One project per team:** no duplicate projects unless approved by the instructor.

You are not expected to reproduce an entire paper or match its full-scale compute. The project should be small enough to run on a normal computer and/or free Colab resources.

---

## 2. Choosing Your Project

Start with the RL Project Options workbook: [RL Project Options — Google Sheets](https://docs.google.com/spreadsheets/d/1-sz1j8kzhep550zxIH1ViIw5urbQDthm/edit?gid=1520005403#gid=1520005403)

The workbook gives you the paper, course-sized reproduction task, possible extension directions, compute/runtime guidance, suggested AI use, and a backup plan.

**Project selection deadline: October 12, 2026.** Open the RL Project Options workbook, choose an available project, and type your name directly in the **Name** column for that project. If you are working with a partner, enter both names in the same row. Do not overwrite names that are already entered. If you want to propose your own paper, obtain instructor approval by October 12 before beginning the project.

> **You may also propose your own paper.** If you find another RL paper you would prefer to work on, you may suggest it to the instructor. It must be approved before you begin. Your proposal should show a feasible course-sized reproduction, one meaningful extension, an evaluation plan, expected compute/runtime, and a backup plan.

When choosing a project:

- Read the paper abstract and enough of the method/results to understand the general problem.
- Check the compute and estimated runtime before committing. Paid compute or specialized hardware is not expected.
- Prefer a project where you can complete a reliable baseline first, then extend it.
- If official GitHub code, pretrained models, datasets, notebooks, or a well-documented public implementation are available, you may use them.

**Using existing code is allowed.** You are not expected to rebuild a research codebase from scratch. Cite the repository/library you use, describe important changes, and understand the parts that matter to your experiment.

> **Minimum vs. Stretch:** The Minimum Project defines the required technical scope; it does not automatically guarantee a particular grade. The Stretch Extension is optional and is not required for full credit.

---

## 3. What Counts as a Meaningful Extension?

An extension is a focused, testable change to the reproduced experiment that lets you ask a new question and compare the outcome with your Core Reproduction. It does not need to be a brand-new RL algorithm or a publication-level contribution.

A good extension follows this pattern:

```mermaid
flowchart LR
    A[Change something] --> B[Make a prediction] --> C[Run the experiment] --> D[Compare with the Core Reproduction] --> E[Explain why the result happened]
```

Examples of meaningful extensions:

- Change an important hyperparameter (for example $\gamma$, exploration rate, learning rate, target-network update frequency) and study its effect.
- Compare two exploration strategies, reward designs, or closely related algorithms.
- Add observation/reward noise, missing information, or another disturbance to test robustness.
- Change model/network size and study the tradeoff between complexity, training time, and performance.
- Change the amount or quality of training data and measure the effect.
- Add, remove, or replace one component of the method and measure what changes.
- Test the method in a second small environment or slightly different dataset.
- Use one of the extension directions in the workbook, or propose another focused question of similar scope.

Usually not enough by itself:

- Running the exact same experiment for more episodes without a research question.
- Changing only a random seed.
- Changing a parameter without explaining why the change is interesting.
- Producing another plot from the same run without investigating a new question.
- Trying many settings and reporting only the best one.
- Asking AI to modify code without understanding what changed or why.

### Using AI to develop your extension

You are encouraged to use AI/LLM tools to brainstorm possible extensions, learn background you have not yet covered in class, compare ideas, and check whether an extension is realistic for the available time and compute. AI can help generate possibilities; your team must choose and justify the final question, make the prediction, run the experiment, and interpret the result.

> **Simple test:** Before running the extension, you should be able to complete: "We want to investigate whether changing ______ affects ______ because we expect ______." If you cannot fill this in clearly, the extension probably needs to be more focused.

---

## 4. Project Proposal / Approval

**Tentative date: October 28, 2026.** Each team gives a short live proposal before full implementation.

**Format:** about 5 minutes, approximately 3-4 slides, followed by brief questions.

The purpose is to confirm that you understand the paper, have a specific experiment, and have chosen a feasible extension — not to give a polished final talk.

Your proposal should cover:

1. **Paper + problem:** What problem does the paper address? Why is RL being used? Explain in your own words.
2. **Main RL idea:** Explain only the method components needed for your project: state/observation, action, reward, policy/value function, learning algorithm, environment/dataset.
3. **Exact reproduction:** What specific result/experiment will you reproduce? State the environment/dataset, algorithm, baseline, evaluation metric, and approximate training budget.
4. **Extension + research question:** What will you change, what question does that change test, and why is it meaningful?
5. **Prediction:** What do you expect to happen and why? This is your initial hypothesis.
6. **Implementation resources:** What library/GitHub repository/starter code/pretrained model will you use, if any?
7. **Feasibility + backup:** Expected compute/runtime and what you will do if training is too slow, unstable, or does not reproduce the expected behavior.

> **Approval check:** A project is ready when the team can clearly explain Problem → Method → Reproduction → Extension → Prediction/Evaluation → Feasibility. The instructor may ask you to narrow or adjust the scope.

---

## 5. Using AI / LLM Tools and Existing Code

**AI use is expected.** The policy is about HOW you use AI, not WHETHER you use it.

You may use ChatGPT, Claude, Gemini, Copilot, or similar tools for:

- learning an RL concept or paper topic that has not yet been covered in lecture;
- explaining equations, algorithms, or unfamiliar parts of the paper;
- generating, modifying, and debugging implementation or plotting code;
- brainstorming extensions and identifying baselines or related work;
- helping interpret unexpected results or improve writing clarity.

**You may also use official GitHub code and public implementations.** The goal is not to prove that you can retype an algorithm from scratch. The goal is to understand the experiment you ran and the claims you make.

You must still be able to explain:

- what the major code components do;
- what goes into and comes out of the algorithm;
- what is being optimized;
- what the important hyperparameters control;
- how the evaluation is performed;
- what you changed relative to the starting implementation.

### Required independent reasoning

- **Predict before you run:** write down what you expect your extension to do and why before running the main extension experiment.
- **Interpret your own results:** "reward increased" is not analysis. Explain why the result may have happened and whether it supports your prediction.
- **Verify** important AI explanations against the paper, course material, documentation, equations, or another reliable source.

### AI-use statement

Include a short 3–5 sentence statement in the final report: which AI tool(s) you used, what you used them for, and one example of something you verified, corrected, rejected, or modified. This is not a penalty section.

### Not acceptable

- Having AI write your prediction after you already know the result.
- Submitting an AI-generated interpretation without checking it against your actual output.
- Copying a full report/analysis without independently checking the claims, numbers, and reasoning.
- Presenting code, equations, explanations, or conclusions that no team member understands.

---

## 6. If Training Does Not Work

Training instability is common in RL. A run that fails to converge is not automatically a failed project. "It did not work" by itself is not sufficient.

If the intended experiment fails:

- show what you attempted and evidence of the problem;
- explain what you investigated and likely causes;
- use the project's backup plan or a smaller controlled version;
- report and analyze the backup experiment honestly.

You will be evaluated on how well you investigate and understand what happened, not on avoiding every failed run.

---

## 7. Final Written Report — Overleaf / IEEE Format

**Tentative due date: December 10, 2026.** Write the report collaboratively in Overleaf using the IEEE Conference template (two-column format).

- Official IEEE Conference Template on Overleaf: [IEEE Conference Template](https://www.overleaf.com/latex/templates/ieee-conference-template/grfzhhncsfqn)
- IEEE Author Center — Authoring Tools and Templates: [IEEE Authoring Tools and Templates](https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/)

**Recommended length:** approximately 5–6 IEEE-format pages, excluding references. Quality and clarity matter more than filling space.

### Required report sections

| Section | Content |
|---|---|
| I. Abstract (~150–200 words) | Problem, method/paper, what you reproduced, your extension, and the headline result. |
| II. Introduction | Problem, why it matters, why RL is appropriate, what the original paper contributes, and what your project investigates. |
| III. Background and Related Work | Only the background needed to understand your project. Briefly explain the original paper and cite relevant sources. |
| IV. Method | Algorithm/approach: relevant state/observation, actions, reward, policy/value function, architecture when needed, and training procedure. Include equations only if you can explain them. |
| V. Experimental Setup | Environment/dataset, implementation/library or repository, important hyperparameters, episodes/steps, metrics, seeds/runs when relevant, compute used, and key differences from the original paper. |
| VI. Core Reproduction | Exactly what you reproduced, your result, and how it compares with the expected behavior/result from the original paper. Exact numerical agreement is not required. |
| VII. Extension and Hypothesis | Your research question, what you changed, why it is meaningful, and the prediction you wrote before running it. |
| VIII. Results and Analysis | Present the main plots/tables. Explain what happened, whether it matched your prediction, why you think it happened, what RL mechanism may explain it, and whether randomness/training instability could matter. |
| IX. Discussion and Limitations | Important limitations such as compute, seeds, simplified environment, reduced dataset, unstable learning, or differences from the original setup; also state what you would try next. |
| X. Conclusion | What you reproduced, what extension you tested, what you found, and the main lesson. |
| XI. AI / LLM Use Statement | 3–5 sentences describing AI use and one example of verification/correction. |
| XII. Team Contributions | Briefly state each member's contribution. Both members remain responsible for understanding the complete project. |
| XIII. References | IEEE-style citations for the original paper and any algorithms, datasets, repositories, libraries, or other sources materially used. |

---

## 8. Final Project Presentation

**Tentative presentation dates: November 30 and December 2, 2026.** Each team gives a ~10-15-minute presentation; brief questions follow. Every team member must participate.

Your presentation should tell a clear story that someone who has not read your paper can follow:

- **Problem & motivation** — what are you studying and why does it matter?
- **Original paper / key RL idea** — only what the audience needs to understand your project.
- **Core reproduction** — what exactly you reproduced, environment/data, and evaluation metric.
- **Extension + research question** — what you changed and why it matters.
- **Prediction** — what you expected before running the extension.
- **Results** — the most important plots/tables, not every run.
- **Interpretation** — what happened, why you think it happened, whether it supported the prediction, and what you learned.
- **Limitations / next step** — one or two important limitations and what you would try next.
- **Takeaway** — one clear message for the class.

### Slide quality and understanding

- Prefer diagrams, plots, and concise text over paragraphs.
- Plots must be readable. Avoid code screenshots unless a very small piece is essential.
- Do not put equations on slides unless you can explain what they mean.
- During questions, either team member may be asked to explain the method, reward, parameter choices, evaluation, plots, extension, AI-generated changes, or limitations.

> **Most important:** You must understand what you present. A polished presentation with weak understanding will score lower than a simple, clear presentation backed by real understanding.

---

## 9. Path to a Straight A: Workshop-Caliber Work

**Distinguished project policy.** If your extension produces results that are better than, or comparable to, the original paper's reported results, OR your extension is a genuine, meaningful improvement to the method with an interesting result — and the work is rigorous and clearly presented enough to be worthy of a workshop paper — you will receive a straight A on the project.

This is judged by the instructor, not self-declared. To qualify, the result must hold up to real scrutiny:

- a fair, apples-to-apples comparison using the same evaluation protocol and a comparable budget whenever possible;
- multiple seeds/runs when appropriate, not one favorable run;
- a clear and honest explanation of why the result happened;
- transparent reporting of failed runs, limitations, and differences from the original setup;
- a result, method change, or insight substantial enough to tell a coherent research story.

A rigorous negative or surprising result may also qualify if it reveals an important limitation, mechanism, or insight and is strong enough to support a workshop-quality research story.

Teams whose work meets this bar will also be offered instructor mentorship toward a possible workshop submission after the course ends. The goal is real, defensible work — not a result that only looks good under course-project scrutiny.

---

## 10. Final Deliverables

By the final submission deadline, submit through Canvas:

- Final IEEE-format report (PDF generated from Overleaf).
- Code — repository link or Canvas upload.
- Final presentation slides.
- AI-use statement and team contributions included in the report.

---

## 11. What Matters Most

Because modern AI tools reduce implementation time, this project does not primarily evaluate how many lines of code you personally wrote. It evaluates whether you understand the problem and method, can explain your experiment, make a meaningful prediction, interpret your results, identify limitations, and verify rather than blindly trust AI output.

> **Final principle:** A technically ambitious project with weak understanding is not better than a simpler project that is carefully designed, correctly analyzed, and clearly explained.
