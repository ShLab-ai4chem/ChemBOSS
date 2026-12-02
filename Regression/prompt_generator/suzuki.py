from .base import BasePromptGenerator

class SuzukiPromptGenerator(BasePromptGenerator):
    """Suzuki项目SFT指令生成器"""
    
    def generate_instruction(self, row_data: dict) -> str:
        """
        生成Suzuki项目的指令
        
        输入数据应包含的字段：
        - Electrophile
        - Nucleophile
        - Ligand
        - Base
        - Catalyst
        - Solvent
        以上均需使用SMILES格式表示
        """
        # 提取字段
        electrophile = row_data.get('Electrophile', '')
        nucleophile = row_data.get('Nucleophile', '')
        ligand = row_data.get('Ligand', '')
        base = row_data.get('Base', '')
        catalyst = row_data.get('Catalyst', '')
        solvent = row_data.get('Solvent', '')
        
        # 构建指令
        instruction = (
            f"Here is a chemical reaction. "
            f"Electrophile is: {electrophile}. "
            f"Nucleophile is: {nucleophile}. "
            f"Product is: CC1=CC=C2C(C=NN2C3OCCCC3)=C1C4=CC=C5C(C=CC=N5)=C4. "
            f"Reaction type is Suzuki Miyaura reaction. "
            "The reaction conditions of this reaction are: "
            f"Solvent: {solvent}. "
            f"Catalyst: CC(=O)[O-].CC(=O)[O-].[Pd+2]. "
            f"Ligand: {ligand}. "
            f"Base: {base}. "
            "What is the yield of this reaction?"
        )
        return instruction