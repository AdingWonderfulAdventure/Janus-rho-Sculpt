from stage3.models.stage3 import Stage3



__all__ = ["Stage3", "load_checkpoint", "load_pretrained"]



def load_checkpoint(checkpoint_path, **load_kwargs) -> Stage3:

    

    return Stage3.load_from_checkpoint(checkpoint_path, **load_kwargs)





def load_pretrained(*args, **kwargs) -> Stage3:

    

    raise FileNotFoundError(

        "Pretrained Stage3 checkpoints are not bundled. Use load_checkpoint() "

        "with a local checkpoint path or configure public artifact hosting."

    )

