# Review threads and pending review

GitHub mechanics not already in Phase 5.

- **`updatePullRequestReview` cannot add a body to a pending review that has none; pass the body at submit (`-F body=@file` on the events endpoint).** (#3592)
- **A pending review is invisible to the author; never credit a later commit to an unpublished comment. GitHub shows no pending body even to you, so preview a body-only review by pasting the read-back body.** (#3453, #5429) Details: [pending-review-is-invisible-to-author](details/pending-review-is-invisible-to-author.md).
- **In `gh api`, only `-F` expands `@file`; `-f body=@x` posts the literal string. Read the body back after every mutation.**
- **Re-run the pre-POST audit on the exact payload file just before POST; use versioned file names so a teammate cannot overwrite your patched file. Run it on every comment, including follow-ups written outside the team flow.** (#3566, #4979) Details: [audit-the-file-you-are-about-to-post](details/audit-the-file-you-are-about-to-post.md).
- **Before replying to an existing thread, compare `gh api user` with each comment's author.** A colleague's agent-written comment is not ours to "self-correct" (#2957).
- **On a GitLab MR, publish draft notes one at a time and check afterwards that the MR's approvals are still empty; a bulk publish can approve the MR. Before publishing, re-list the live drafts and grep the rest for anything a deleted draft defined.** A draft `PUT` must resend `position` or it loses its anchor.
