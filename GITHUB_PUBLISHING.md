# Publishing MUSE to GitHub

## Recommended repository settings

- Repository name: `MUSE`
- Description: `Mutation-guided uncertainty-aware search for low-data protein engineering`
- Visibility: use **Private** until author, institutional, journal, data, and license approval are confirmed; switch to **Public** when cleared.
- Initialize the GitHub repository without a README, `.gitignore`, or license because those files already exist in this package.

## Upload with Git

After creating an empty repository on GitHub, open a terminal in this folder and run:

```bash
git init
git branch -M main
git add .
git commit -m "Initial MUSE v2.3.1 release"
git remote add origin https://github.com/OWNER/MUSE.git
git push -u origin main
```

Replace `OWNER` with the GitHub account or organization name.

## Upload with GitHub Desktop

1. Choose **File > Add local repository** and select this folder.
2. If prompted, create a repository in this folder.
3. Commit all files with the message `Initial MUSE v2.3.1 release`.
4. Choose **Publish repository** and select Private or Public.

## After the first push

1. Open the **Actions** tab and confirm the test workflow passes.
2. Review the **Cite this repository** panel generated from `CITATION.cff`.
3. Add repository topics such as `protein-engineering`, `directed-evolution`, `active-learning`, `pytorch`, and `enzyme-engineering`.
4. Create a release tagged `v2.3.1` only after the public-release checklist is complete.
5. Add the article DOI to `CITATION.cff` and the README after publication.
