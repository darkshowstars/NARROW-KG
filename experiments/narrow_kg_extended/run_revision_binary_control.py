"""Direct supervision control in isolated outputs, with the same full architecture."""
import run_revision_ablations as revision

if __name__ == '__main__':
    revision.VARIANTS = ('binary_supervision',)
    revision.OUT = revision.HERE / 'outputs/review_binary_control'
    revision.main()
