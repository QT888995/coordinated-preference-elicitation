from .allocation import network_menu
from .counts import model_certificates
from .pricing import pricing
from .rankings import ranking_profiles
from .scale import large_networks
from .stopping import screening


def run():
    ranking_profiles()
    network_menu()
    large_networks()
    model_certificates()
    pricing()
    screening()
