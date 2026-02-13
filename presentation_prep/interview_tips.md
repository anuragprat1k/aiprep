# Interview Tips: Research Presentation Round

Guidance for delivering a strong 25-minute technical presentation followed by 15-20 minutes of open discussion at an LLM research interview.

---

## Structuring a Technical Presentation for a Research Audience

### The Overall Arc

A research presentation should tell a coherent story with a clear narrative thread. Do not just present a list of facts. The audience should understand, at every moment, *why* you are telling them what you are telling them.

**Recommended structure:**

1. **Opening (2-3 minutes, 2-3 slides)**: Motivate the problem clearly. Why should the audience care? What is the gap in current approaches? State your thesis or main message up front. A research audience appreciates knowing where you are going.

2. **Background and Context (5-7 minutes, 4-5 slides)**: Establish shared vocabulary and context. Cover just enough background so the rest of the talk is self-contained. Do not over-explain things the audience already knows -- calibrate to the room.

3. **Core Technical Content (12-15 minutes, 6-8 slides)**: This is the heart of the presentation. Go deep on the key ideas, methods, and results. Derive key equations if they are central to the insight. Show experimental evidence. Compare approaches.

4. **Synthesis and Opinion (3-5 minutes, 2-3 slides)**: What does this all mean? What is your perspective? What are the open problems? This is where you demonstrate independent thinking. End with a concrete open question or provocative claim to seed the discussion.

### Slide Design Principles

- **One idea per slide.** If a slide has more than one main point, split it.
- **Minimize text.** Use keywords and short phrases, not paragraphs. You are the presenter, not the slides.
- **Diagrams over text.** A good diagram of the RLHF pipeline or DPO derivation is worth ten bullet points.
- **Equations when they matter.** Show the key loss functions -- this audience will appreciate them. But explain the intuition, not just the math.
- **Consistent notation.** Define notation once and use it throughout. Inconsistent notation is distracting.
- **No animations or builds unless necessary.** They slow you down and can break.
- **Include citations on slides.** "(Rafailov et al., 2023)" on the relevant slide shows you know the literature.

### Pacing

- **Target ~1.5 minutes per slide** for a 25-minute talk with 17-18 slides.
- **Rehearse with a timer.** Most people underestimate how long they will take. Cut material rather than rushing.
- **Leave 2-3 slides as backup.** If you run short, you have extra content. If you run long, you skip them gracefully.
- **Do not rush the opening.** If the audience does not understand the motivation, nothing else matters.
- **Slow down on key technical slides.** Speed through background, invest time on the novel or insightful parts.

---

## Common Mistakes to Avoid

### Content Mistakes

1. **Too much breadth, not enough depth.** A survey of 20 methods at surface level is less impressive than a deep dive into 5 methods with insight. The panel wants to see you can go deep, not that you can read paper titles.

2. **No personal perspective.** Summarizing the literature is necessary but not sufficient. The panel wants to hear *your* opinions. "I think DPO's main limitation is X because Y" is much more valuable than "DPO has been shown to have some limitations."

3. **Ignoring limitations.** Presenting a method as flawless signals either lack of understanding or intellectual dishonesty. Every method has failure modes. Discussing them proactively builds credibility.

4. **Recency bias.** Do not only cover 2024-2025 papers. Show you understand the foundations. Connecting a recent method back to a 2017 paper demonstrates depth.

5. **Overpromising.** Do not claim to be an expert on everything. It is better to say "I have deep expertise in X and working knowledge of Y" than to overstate and get caught.

### Delivery Mistakes

6. **Reading from slides.** The audience can read. Your job is to explain, contextualize, and provide insight that is not on the slide.

7. **Not making eye contact.** Look at the audience (or camera), not at your slides or notes. This is especially important during questions.

8. **Rushing through the last slides.** Running out of time is a planning failure. It is far better to cut slides in advance than to speed-talk through the final five minutes.

9. **Not pausing.** After making a key point, pause for a moment. Let it land. Constant talking without breaks is exhausting to listen to.

10. **Defensive body language during questions.** Crossing arms, looking down, or getting visibly flustered signals insecurity. Stay open and engaged, even when challenged.

### Structural Mistakes

11. **No clear takeaway.** At the end of the talk, the audience should be able to state your main message in one sentence. If they cannot, your talk was not focused enough.

12. **The "data dump" presentation.** Presenting every result from every paper you read is not a presentation -- it is a literature review read aloud. Be selective.

13. **Skipping motivation.** Jumping straight into methods without explaining why anyone should care about the problem.

---

## Handling Questions You Do Not Know the Answer To

This is the most important skill in the discussion portion. Every candidate gets questions they cannot fully answer. What differentiates strong candidates is how they handle it.

### The Framework

1. **Acknowledge honestly.** "That is a great question -- I have not thought about that specifically" or "I am not sure of the exact result, but let me reason through it." Pretending to know something you do not is the fastest way to lose credibility.

2. **Reason out loud.** Even if you do not know the final answer, walk through your reasoning. "My intuition would be X because Y, but I would want to verify Z." This shows your thinking process, which is what the panel is actually evaluating.

3. **Connect to what you do know.** "I have not read that specific paper, but the related work by [Author] on [Topic] suggests that..." This demonstrates breadth and the ability to transfer knowledge.

4. **Be specific about what you do not know.** "I know the high-level idea of IPO but I have not worked through the derivation in detail" is much better than vague hand-waving.

5. **Offer to follow up.** "I would need to think about that more carefully -- I would be happy to follow up with my thoughts after the interview." This shows intellectual honesty and genuine interest.

### What NOT to Do

- Do not bluff. Research audiences detect bluffing quickly and it destroys trust.
- Do not give a non-answer. "That is a complex question" without then actually engaging with it is evasive.
- Do not redirect to a different topic to avoid the question. Answer what was asked.
- Do not apologize excessively. "I do not know" is fine. "I am so sorry, I really should know this, I feel terrible" is not.

---

## Demonstrating Depth vs Breadth

A research interview evaluates both, but they are demonstrated differently.

### Showing Depth

- **Derive a key result.** If you can derive the DPO loss from the RLHF objective on a whiteboard, that demonstrates deep understanding.
- **Discuss failure modes.** Knowing when and why a method breaks shows you have worked with it, not just read about it.
- **Explain design decisions.** "The KL penalty is per-token rather than per-sequence because..." shows you understand implementation details.
- **Connect theory to practice.** "In theory, DPO and RLHF optimize the same objective, but in practice the off-policy issue means..." shows real understanding.
- **Discuss specific numerical details.** "The reward model typically uses a learning rate of 1e-5 with 1 epoch of training because overfitting is a major risk" shows hands-on experience.

### Showing Breadth

- **Cross-reference across topics.** "This connects to the process supervision literature because..." shows you see the big picture.
- **Mention recent work naturally.** Referencing a 2024-2025 paper in passing (not as the focus) shows you are current.
- **Draw connections to adjacent fields.** "This is related to the exploration-exploitation tradeoff in bandit problems" shows broader ML knowledge.
- **Have an opinion on the field's direction.** "I think the trend toward RL for reasoning is more important than most people realize because..." shows you think about the landscape.

### The Balance

The ideal is a T-shape: go very deep on 2-3 topics (your "spike") and demonstrate working knowledge of the broader field. The presentation should showcase your depth. The discussion is where breadth shows.

---

## Tips for the Open Discussion Portion

### Before the Discussion Starts

- **End your presentation with an open question.** This gives the panel a natural starting point and lets you steer the initial direction.
- **Have 3-5 "pocket" topics ready.** These are areas where you have strong opinions and can speak at length. If a discussion stalls, you can naturally bring one in.
- **Know your "edge."** What do you know that most candidates do not? Be ready to steer toward it.

### During the Discussion

1. **Listen carefully to the full question before responding.** Do not start answering before the questioner finishes. Take 2-3 seconds to think. A thoughtful pause is always better than a rushed answer.

2. **Treat it as a conversation, not an interrogation.** The best discussions feel like a collegial back-and-forth between researchers. Ask clarifying questions. Build on the questioner's point. Say "that is an interesting framing -- I had been thinking about it differently..."

3. **Be willing to change your mind.** If a panelist makes a good point that challenges your view, acknowledge it. "That is a fair point -- I had not considered that angle. It does change my view on..." This shows intellectual humility and the ability to learn in real time.

4. **Do not monologue.** Keep answers to 1-2 minutes unless explicitly asked to go deeper. It is better to give a concise answer and let the panel ask follow-ups than to give a 5-minute answer that covers everything.

5. **Use concrete examples.** Abstract claims are less convincing than specific examples. Instead of "DPO can overfit," say "In my experience, DPO on small preference datasets (~5K examples) often shows the implicit reward diverging after epoch 2, which I interpret as overfitting to the specific phrasing of the preference data."

6. **Acknowledge uncertainty.** Saying "I think X, but I am only about 60% confident because Y" is much stronger than false certainty. Research is about calibrated uncertainty.

7. **Ask the panel questions.** If appropriate, ask what they have found in their work. "Has your team seen similar issues with reward hacking?" shows genuine interest and turns the discussion into collaboration.

### Common Discussion Patterns

**The "go deeper" question:** "Can you explain that in more detail?" -- They want to see if your understanding is surface-level or genuine. Go to the math, the implementation detail, or the failure mode.

**The "what if" question:** "What if we changed X -- how would that affect Y?" -- They want to see how you reason about novel scenarios. Think out loud, state your assumptions, and give a reasoned answer.

**The "disagreement" question:** "I think X is actually better because Z -- what do you think?" -- This is not adversarial; they want to see how you engage with disagreement. Acknowledge the point, give your counterargument, and find common ground.

**The "practical" question:** "How would you actually implement this?" -- They want to see if you can bridge theory and practice. Discuss infrastructure, data pipelines, monitoring, and evaluation.

**The "vision" question:** "Where do you think this field is going?" -- They want to see if you think about the big picture. Have a clear, opinionated answer that is grounded in evidence.

### Closing the Discussion

- If given the chance to make a closing statement, reiterate your main message and what excites you about the field.
- Express genuine enthusiasm for the research direction of the team.
- Thank the panel for the discussion -- it should feel natural, not performative.

---

## Pre-Interview Checklist

### One Week Before
- [ ] Choose your presentation topic and finalize the outline
- [ ] Draft all slides
- [ ] Rehearse the full presentation at least twice with a timer
- [ ] Prepare answers for the 10 likely follow-up questions for your chosen topic

### Two Days Before
- [ ] Final rehearsal -- ideally with a friend or colleague as audience
- [ ] Cut any slides that you consistently rush through
- [ ] Review the key papers reference list -- be ready to discuss any of them
- [ ] Prepare your "pocket" discussion topics

### Day Of
- [ ] Review your slides once more (do not over-rehearse on the day)
- [ ] Check all technical setup: screen sharing, slide format, backup PDF
- [ ] Have the key_papers.md reference available for quick consultation before the talk (not during)
- [ ] Take a few minutes to mentally rehearse your opening -- the first 2 minutes set the tone

### Mindset
- You are having a technical conversation with future colleagues, not defending a thesis.
- They want you to succeed -- they are looking for reasons to hire you, not reasons to reject you.
- Showing how you think is more important than having all the right answers.
- Genuine enthusiasm and intellectual curiosity are impossible to fake and always impressive.
