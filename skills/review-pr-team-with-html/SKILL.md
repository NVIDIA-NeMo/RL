---
name: review-pr-team-with-html
description: /review-pr-team plus an HTML explainer (public for GitHub, internal for GitLab)
argument-hint: "<pr-number>"
user-invocable: true
---

# Team PR Review + HTML Explainer

Run `/review-pr-team <pr-number>`, and use what the review learned to build an
explainer page (or pages) with the HTML skill picked below. The page shows what the PR
does and, if the review found one, the major bug.

This skill only changes **when** things happen. Follow both skills in full for **how**.
Everything in them still applies: the devil-advocate gate, the pre-POST audit, the page limits, the public-site check.

## Pick the HTML skill first

Do this before starting the review.

- **GitHub PR** → `/pr-html-concise-public` (public GitHub Pages site).
- **GitLab MR** (a `$GITLAB_HOST/<project>/-/merge_requests/<n>` URL) → the code is
  internal, so the page must be too. **Never** use `/pr-html-concise-public` for a
  GitLab MR. Instead, look through the user's available skills for a private
  counterpart: one that makes the same kind of PR/MR explainer but uploads to an
  internal or private site (for example, a name like `pr-html-concise-private`, or a
  description that says "internal"). Use it if there is an obvious match.
  - If there is no obvious match, **stop** and tell the user you cannot make the HTML
    page until they say where to put it, or name a skill that explains how. Do not
    fall back to the public skill.

Below, "the HTML skill" means the one you picked.

## Workflow

1. **Review.** Run `/review-pr-team <pr-number>` through Phase 3 (collation), including the devil-advocate hard gate. Findings are final only after that gate.

2. **Build the page(s) — before staging (Phase 4).** Now that you
   understand the PR and its confirmed findings, run the HTML skill on the PR:
   - Pick the page set with its Step 0 table. A new feature gets the comparison page
     first. A **major bug** is a Critical finding that devil-advocate confirmed, and it
     gets its own page showing the failure and the fix. Minor findings stay in the review
     comments only.
   - Use only confirmed findings. Never put a finding on the page that devil-advocate
     disputed or that you dropped.
   - The review comments do not exist yet, so leave out the comment links for now
     (step 5 adds them).
   - Upload as its "Site setup and upload" section says, and cross-link the pages if there are several.

3. **Show the preview.** Print the normal Phase 4 findings preview, and add the page
   link(s) at the top. Then stage without asking, as Phase 4 says.
   - If the user cancels at the publish question, ask whether to take the page(s) down.
     They are already live (public for GitHub, internal for GitLab).

4. **Stage.** When staging the pending review (GitLab: the draft notes), add one line to
   the end of the review body (GitLab: the summary note): `Visual explainer: <url>` (one line per page).

5. **Add the comment links, then re-upload.** Once the pending review exists:
   - Get each staged comment's ID:
     `gh api repos/NVIDIA-NeMo/RL/pulls/<pr>/reviews/<review-id>/comments --jq '.[] | {id, path, line}'`
   - For each page section that explains a finding, add the `.cref` link from
     the HTML skill pointing at
     `https://github.com/NVIDIA-NeMo/RL/pull/<pr>#discussion_r<id>`.
   - Re-upload to the **same filename**, so the URL in the review body stays correct.
   - These links only work for others after the review is published. That is expected.
   - **GitLab:** draft notes have no note ID until they are published, so skip this step
     now and do it right after publishing in step 7. Get the IDs with
     `glab api projects/<url-encoded-project>/merge_requests/<n>/notes`, link to
     `https://$GITLAB_HOST/<project>/-/merge_requests/<n>#note_<id>`, and
     re-upload to the same filename.

6. **Print the links.** As soon as steps 4 and 5 are done, end your message with this block, so the user never has to dig back through the history for the URLs:

   ```
   **Links**
   - Pending review: https://github.com/NVIDIA-NeMo/RL/pull/<pr>#pullrequestreview-<review-id>
     (GitLab: the MR URL, since draft notes have no link of their own)
   - Explainer: <page-url>          (one line per page)
   ```

   Use the real review ID from staging and the final uploaded page URL(s). Put the block at the very end of the message, after any other text.

7. **Publish.** Continue the normal Phase 5 flow and ask Publish / Edit / Cancel. If an
   edit changes a finding that a page shows, update the page and re-upload before
   publishing. For a GitLab MR, add the comment links (step 5) after publishing. Print the **Links** block again after any edit, and after publishing.
