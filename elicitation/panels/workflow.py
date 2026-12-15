from elicitation.paths import OUTPUT


def run(smoke=False):
    from . import certificates, checks, fixtures, frontiers, pricing, replay, summary

    (OUTPUT / "results").mkdir()
    if smoke:
        fixtures.main()
        return
    frontiers.main()
    pricing.main()
    certificates.main()
    replay.main()
    summary.main()
    checks.main()
