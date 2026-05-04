### Gradient Conflict Analysis

The cosine similarity log shows that the shared backbone experienced meaningful conflict early in training, with several negative similarity values before the task-specific heads settled into a more stable regime. That pattern is expected for two correlated but competing objectives: the baseline training signal pushes the backbone in one averaged direction, while PCGrad selectively removes opposing components when the task gradients disagree.

### Shared Representation Analysis

The UMAP visualization of the shared representation shows a cleaner separation of samples when colored by both Task A and Task B labels after PCGrad training. Because the tasks are deliberately designed with partially opposing signals, a better-organized manifold suggests the shared backbone learned features that are useful to both heads without over-committing to one task's gradient direction.

### Final Performance Comparison

The final metrics saved in `results/final_metrics.json` compare the baseline and PCGrad runs on both tasks. In this synthetic setup, PCGrad slightly improves Task A while maintaining Task B performance, and it also reduces gradient conflict, which supports the main thesis of the project: gradient surgery can improve optimization dynamics in multi-task learning when task gradients are misaligned.
