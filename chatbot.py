import streamlit as st
import google.generativeai as genai
from diagrams import Diagram, Cluster
import json
import re
import os
import tempfile
import zipfile
import io
from rag_engine import NetworkRAG

# Configuration de l'API Gemini
GEMINI_API_KEY = "AIzaSyCtuHTkRm4LRs2A_lK2YQVJqiJ8bIntVu0"
genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel('gemini-2.0-flash-exp')

# Configuration de la page
st.set_page_config(
    page_title="Générateur d'Architecture Réseau IA",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personnalisé
st.markdown("""
<style>
    .main-header { font-size: 2.5rem; color: #1E3A8A; text-align: center; margin-bottom: 1rem; }
    .stButton > button { width: 100%; background-color: #3B82F6; color: white; font-weight: bold; }
    .chat-card { 
        padding: 1.5rem; 
        border-radius: 10px; 
        border: 1px solid #E2E8F0; 
        background-color: #F8FAFC;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Titre principal
st.markdown('<h1 class="main-header">🌐 Architecte Réseau IA</h1>', unsafe_allow_html=True)

# Sidebar pour la configuration
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    selected_model = "gemini-1.5-flash"
    
    st.markdown("---")
    project_name = st.text_input("Nom du projet", "Mon Projet Réseau")
    user_count = st.number_input("Nombre d'utilisateurs", 1, 10000, 5)

    st.markdown("---")
    st.markdown("### 🔧 Paramètres IA")
    temperature = st.slider("Température", 0.0, 1.0, 0.1, 0.1)
    max_tokens = st.slider("Max tokens", 500, 8192, 4000, 100)

    st.markdown("---")
    st.markdown("### 📚 RAG (Documents PDF)")
    if 'rag' not in st.session_state:
        st.session_state.rag = NetworkRAG()
    
    indexed = st.session_state.rag.is_indexed()
    if indexed:
        st.success("✅ Documents indexés (Prêt)")
        btn_label = "🔄 Re-indexer les documents"
    else:
        st.warning("⚠️ Aucun index trouvé")
        btn_label = "🚀 Indexer les documents"

    if st.button(btn_label):
        status_container = st.empty()
        def update_status(msg):
            status_container.info(msg)
        
        with st.spinner("Indexation en cours..."):
            result = st.session_state.rag.index_documents(status_callback=update_status)
            status_container.success(result)
            st.rerun()

# Classe pour créer des composants réseau
class NetworkComponent:
    @staticmethod
    def create_component(comp_type, label):
        from diagrams.onprem.compute import Server
        from diagrams.onprem.network import Internet, Haproxy
        from diagrams.onprem.database import PostgreSQL
        from diagrams.onprem.client import User, Client
        from diagrams.generic.network import Router, Switch, Firewall, VPN
        from diagrams.generic.device import Mobile, Tablet
        from diagrams.generic.storage import Storage
        from diagrams.programming.flowchart import Database
        
        t = comp_type.lower()
        if 'router' in t: return Router(label)
        if 'switch' in t: return Switch(label)
        if 'firewall' in t: return Firewall(label)
        if 'vpn' in t: return VPN(label)
        if 'loadbalancer' in t or 'lb' in t: return Haproxy(label)
        if 'database' in t or 'db' in t: return PostgreSQL(label)
        if 'storage' in t: return Storage(label)
        if 'server' in t: return Server(label)
        if 'user' in t or 'users' in t: return User(label)
        if 'workstation' in t or 'pc' in t: return Client(label)
        if 'mobile' in t or 'phone' in t: return Mobile(label)
        if 'tablet' in t: return Tablet(label)
        if 'internet' in t or 'wan' in t: return Internet(label)
        if 'wifi' in t: return Internet("WiFi")
        return Server(label)

def analyze_network_specs(specs_text):
    schema = {
        "architecture_name": "Nom",
        "description": "Description",
        "zones": ["Zone1", "Zone2"],
        "components": [{"name": "id", "type": "type", "label": "label", "zone": "zone"}],
        "connections": [{"from": "id1", "to": "id2"}]
    }
    
    example_json = {
        "architecture_name": "Standard Secure Office",
        "description": "Exemple de topologie professionnelle avec Switch et Firewall.",
        "zones": ["WAN", "LAN"],
        "components": [
            {"id": "router", "type": "router", "label": "Edge Router", "zone": "WAN"},
            {"id": "fw", "type": "firewall", "label": "Main Firewall", "zone": "WAN"},
            {"id": "sw_lan", "type": "switch", "label": "Core Switch", "zone": "LAN"},
            {"id": "user1", "type": "user", "label": "User PC 1", "zone": "LAN"}
        ],
        "connections": [
            {"from": "router", "to": "fw"},
            {"from": "fw", "to": "sw_lan"},
            {"from": "sw_lan", "to": "user1"}
        ]
    }

    prompt = f"""
    Expert Architecte CCIE. Génère le JSON d'architecture pour le besoin suivant.
    
    RÈGLES CRITIQUES :
    1. TOPOLOGIE : PC/Serveurs -> Switch -> Firewall -> Router -> WAN.
    2. ZONES : "WAN", "DMZ" (serveurs publics), "LAN" (utilisateurs), "DATABASE".
    3. SWITCH : Obligatoire pour connecter les équipements d'une même zone.
    
    BESOIN : {specs_text}
    
    Format JSON strict : {json.dumps(schema)}
    Répond UNIQUEMENT en JSON.
    """
    
    try:
        # Configuration des paramètres de génération
        generation_config = {
            "temperature": temperature,
            "top_p": 0.95,
            "top_k": 40,
            "max_output_tokens": max_tokens,
            "response_mime_type": "application/json",
        }
        
        # Retry logic for Quota Exceeded (429)
        import time
        max_retries = 3
        for attempt in range(max_retries):
            try:
                response = model.generate_content(
                    contents=[
                        {"role": "user", "parts": [
                            {"text": "Tu es un générateur de JSON technique. Ne parle pas, donne uniquement le code JSON d'architecture réseau en fonction de la demande de l'utilisateur."},
                            {"text": prompt}
                        ]}
                    ],
                    generation_config=generation_config
                )
                break # Success
            except Exception as e:
                if "429" in str(e) or "quota" in str(e).lower():
                    if attempt < max_retries - 1:
                        st.warning(f"⚠️ Limite d'usage atteinte (Quota). Nouvelle tentative dans 10 secondes... ({attempt+1}/{max_retries})")
                        time.sleep(10)
                        continue
                raise e # Re-raise if not quota error or retries exhausted
        content = response.text.strip()
        
        # Recherche gourmande (greedy) du JSON : trouve la première '{' et la dernière '}'
        import re
        json_match = re.search(r'(\{.*\})', content, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError as e:
                # Si le bloc entier échoue, on tente de trouver des petits blocs (fallback)
                matches = re.findall(r'(\{.*?\})', content, re.DOTALL)
                for match in reversed(matches):
                    try:
                        data = json.loads(match)
                        if "components" in data: return data
                    except: continue
                st.error(f"Erreur de syntaxe JSON : {str(e)}")
                with st.expander("Détails de la réponse IA (Debug)"):
                    st.code(content)
        else:
            st.error("L'IA n'a pas renvoyé de format JSON valide.")
            with st.expander("Réponse brute de l'IA (Debug)"):
                st.code(content)
        
        return None
    except Exception as e:
        st.error(f"Erreur système IA : {str(e)}")
        return None

def generate_network_diagram(architecture_data):
    try:
        tmp_dir = tempfile.mkdtemp()
        filename = os.path.join(tmp_dir, "diagram")
        
        # Configuration visuelle pour une meilleure occupation de l'espace
        graph_attr = {
            "fontsize": "20",
            "ranksep": "2.0",  # Augmentation pour étaler horizontalement
            "nodesep": "0.8",  # Espace entre les icônes
            "pad": "0.2",
            "splines": "ortho" # Lignes droites et professionnelles
        }
        node_attr = {
            "width": "0.6",
            "height": "0.6",
            "fontsize": "10"
        }

        with Diagram(architecture_data.get("architecture_name", "Architecture"),
                     show=False, filename=filename, direction="LR", outformat="png",
                     graph_attr=graph_attr, node_attr=node_attr):
            instances = {}
            zones_data = architecture_data.get("zones", ["Default"])
            components = architecture_data.get("components", [])
            comp_by_zone = {}
            for comp in components:
                z = comp.get("zone", "Default")
                comp_by_zone.setdefault(z, []).append(comp)

            # Ordre de création préféré pour forcer l'affichage de Gauche à Droite
            preferred_order = ["WAN", "Internet", "Firewall", "DMZ", "Gateway", "LAN", "Users", "Management", "Database", "Storage"]
            
            # Trier les zones existantes selon l'ordre préféré
            existing_zones = list(comp_by_zone.keys())
            sorted_zones = sorted(existing_zones, key=lambda x: preferred_order.index(x) if x in preferred_order else 99)

            # Création des Clusters dans l'ordre trié
            for zone_name in sorted_zones:
                zone_comps = comp_by_zone[zone_name]
                if zone_name != "Default":
                    with Cluster(zone_name):
                        for comp in zone_comps:
                            comp_name = comp.get("name")
                            instances[comp_name] = NetworkComponent.create_component(comp.get("type"), comp.get("label"))
                else:
                    # Composants par défaut (hors zones)
                    for comp in zone_comps:
                        comp_name = comp.get("name")
                        instances[comp_name] = NetworkComponent.create_component(comp.get("type"), comp.get("label"))

            for conn in architecture_data.get("connections", []):
                src, dst = conn.get("from"), conn.get("to")
                if src in instances and dst in instances:
                    instances[src] >> instances[dst]

        with open(filename + ".png", "rb") as f:
            image_bytes = f.read()
        os.unlink(filename + ".png")
        os.rmdir(tmp_dir)
        return image_bytes
    except Exception as e:
        st.error(f"Erreur diagramme : {str(e)}")
        return None

def create_download_zip(architecture, diagram_bytes, explanation, configs):
    """Crée un fichier ZIP contenant tous les artefacts du projet."""
    zip_buffer = io.BytesIO()
    
    with zipfile.ZipFile(zip_buffer, "a", zipfile.ZIP_DEFLATED, False) as zip_file:
        # 1. Architecture JSON
        json_str = json.dumps(architecture, indent=2)
        zip_file.writestr("architecture.json", json_str)
        
        # 2. Diagramme PNG
        if diagram_bytes:
            zip_file.writestr("diagram.png", diagram_bytes)
            
        # 3. README / Rapport
        readme_content = f"""# Projet Architecture Réseau: {architecture.get('architecture_name', 'Projet')}

## Description
{architecture.get('description', '')}

## Analyse Technique
{explanation}

## Contenu du Pack
- architecture.json : Données brutes
- diagram.png : Schéma visuel
- configs/ : Scripts de configuration
"""
        zip_file.writestr("README.md", readme_content)
        
        # 4. Configurations
        for comp_name, cfg in configs.items():
            clean_name = re.sub(r'[\\/*?:"<>|]', "", comp_name) # Sanitize filename
            zip_file.writestr(f"configs/{clean_name}.txt", cfg)
            
    return zip_buffer.getvalue()

# Session State for Chat
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display conversion history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        if "architecture" in message:
            arch = message["architecture"]
            st.markdown(f"**{arch['architecture_name']}**")
            st.info(arch['description'])
            
            if "diagram_bytes" in message:
                st.image(message["diagram_bytes"], width="stretch")
            
            # Affichage automatique de l'explication technique
            if "explanation" in message:
                with st.expander("🔍 Analyse Technique de l'Architecte", expanded=True):
                    st.markdown(message["explanation"])
            
            # Affichage automatique des configurations
            if "configurations" in message:
                with st.expander("📄 Scripts de Configuration CLI", expanded=False):
                    for comp_name, config_text in message["configurations"].items():
                        st.markdown(f"### {comp_name}")
                        st.markdown(config_text)
                        st.markdown("---")
            
            # Bouton de Téléchargement
            zip_data = create_download_zip(
                arch, 
                message.get("diagram_bytes"), 
                message.get("explanation", ""), 
                message.get("configurations", {})
            )
            
            st.download_button(
                label="📥 Télécharger le Pack Architecture (.zip)",
                data=zip_data,
                file_name=f"architecture_{arch.get('architecture_name', 'projet')}.zip",
                mime="application/zip",
                key=f"dl_{message.get('architecture_name')}_{st.session_state.messages.index(message)}"
            )

# User Input
if prompt := st.chat_input("Ex: J'ai besoin d'un site e-commerce avec 3 serveurs web et une DB isolée..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.rerun()

# Processing Logic (Outside input to handle rerun properly if needed, but here simple flow)
if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
    user_msg = st.session_state.messages[-1]
    with st.chat_message("assistant"):
        with st.spinner("Conception de l'architecture..."):
            full_specs = f"PROJET: {project_name}\nUTILISATEURS: {user_count}\nBESOIN: {user_msg['content']}"
            architecture = analyze_network_specs(full_specs)
            
            if architecture:
                # 1. Diagramme
                diagram_bytes = generate_network_diagram(architecture)
                
                # 2. Explication automatique (si RAG prêt)
                explanation = "Documentation non indexée."
                if st.session_state.rag.is_indexed():
                    with st.spinner("Audit technique en cours..."):
                        explanation = st.session_state.rag.explain_architecture(architecture)
                
                # 3. Configurations automatiques pour les équipements clés
                configs = {}
                if st.session_state.rag.is_indexed():
                    with st.spinner("Génération des scripts CLI..."):
                        # Filtrage plus robuste (insensible à la casse, mots clés)
                        for comp in architecture.get('components', []):
                            c_type = comp.get('type', '').lower()
                            c_label = comp.get('label', '')
                            # On génère la config pour tout ce qui ressemble à du réseau/sécurité/serveur
                            keywords = ['firewall', 'router', 'switch', 'vpn', 'lb', 'loadbalancer', 'proxy', 'server', 'db', 'database']
                            if any(k in c_type for k in keywords):
                                cfg = st.session_state.rag.get_component_config(
                                    comp.get('type'), c_label, full_specs
                                )
                                if cfg and "⚠️" not in cfg: # Eviter les messages d'erreur vides
                                    configs[c_label] = cfg
                
                response_content = f"J'ai conçu votre architecture réseau pour le projet **{project_name}**."
                
                # Add assistant response to history
                st.session_state.messages.append({
                    "role": "assistant", 
                    "content": response_content,
                    "architecture": architecture,
                    "diagram_bytes": diagram_bytes,
                    "explanation": explanation,
                    "configurations": configs,
                    "original_specs": full_specs
                })
            else:
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": "⚠️ Désolé, je n'ai pas pu concevoir l'architecture à partir de ces spécifications. Veuillez réessayer avec plus de détails."
                })
            st.rerun()
